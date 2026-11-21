"""Independent source-cited JSON generation check with original local Qwen weights."""
import json,re,hashlib,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from study import OUT,RAW,write
W=OUT/'documents';KEYS={'value','unit','source'}
def day(time):return datetime.fromtimestamp(time,timezone.utc).date().isoformat()
def main():
    start=time.time();torch.set_num_threads(6);torch.set_num_interop_threads(1)
    pp=json.loads((W/'capacity_sources.json').read_text())
    pp=sorted(pp,key=lambda g:hashlib.sha256(('json-eval'+g['group']).encode()).hexdigest())
    qa=[];rng=np.random.default_rng(2208)
    for j,g in enumerate(pp[:8]):
        old,new=g['records'];dist=pp[(j+9)%len(pp)]['records'][1]
        for mode in ['old','current','future_only','missing']:
            asof=day(old['asof']) if mode in ['old','future_only'] else day(new['asof'])
            recs={'old':[old,new,dist],'current':[old,new,dist],'future_only':[new,dist],'missing':[dist]}[mode]
            recs=[recs[z] for z in rng.permutation(len(recs))]
            tag={i:'S'+str(i+1) for i in range(len(recs))}
            expected=old if mode=='old' else new if mode=='current' else None
            correct=dict(value=None,unit=None,source=None)
            if expected:
                ix=next(i for i,r in enumerate(recs) if r==expected);correct=dict(value=expected['value'],unit=expected['unit'],source=tag[ix])
            short=lambda r:Path(r['path']).stem
            snippets='\n'.join(f"{tag[i]} | parameter set={short(r)} | effective={day(r['asof'])} | {r['text']}" for i,r in enumerate(recs))
            text=(f"What is nominal cell capacity for parameter set {short(old)} as of {asof}? Use the latest eligible record for that exact set. "
                  'Reply with only a JSON object with keys value, unit, source. Use a number, the unit exactly as printed inside square brackets, and the supporting S label. '
                  'If the requested source is absent or later than the date, return {"value":null,"unit":null,"source":null}.\nRecords:\n'+snippets)
            qa.append(dict(group=g['group'],mode=mode,prompt=text,gold=correct))
    model=AutoModelForCausalLM.from_pretrained(str(RAW/'qwen_hf'),dtype=torch.bfloat16,local_files_only=True,attn_implementation='sdpa').eval()
    tok=AutoTokenizer.from_pretrained(str(RAW/'qwen_hf'),local_files_only=True);tok.padding_side='left'
    texts=[tok.apply_chat_template([{'role':'system','content':'Extract the requested fact from the supplied release records. Respect the requested effective date.'},{'role':'user','content':q['prompt']}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for q in qa]
    with torch.inference_mode():
        for i in range(0,len(texts),4):
            enc=tok(texts[i:i+4],return_tensors='pt',padding=True,add_special_tokens=False)
            prediction=model.generate(**enc,do_sample=False,max_new_tokens=64,pad_token_id=tok.pad_token_id)
            outputs=tok.batch_decode(prediction[:,enc.input_ids.shape[1]:],skip_special_tokens=True)
            for k,raw in enumerate(outputs,i):
                q=qa[k];q['response']=raw.strip()
                try:parsed=json.loads(q['response'])
                except ValueError:parsed=None
                schema=isinstance(parsed,dict) and set(parsed)==KEYS;q['valid_schema']=schema
                q['value_unit']=bool(schema and (parsed['value'],parsed['unit'])==(q['gold']['value'],q['gold']['unit']))
                q['exact']=bool(schema and parsed==q['gold'])
            print('generated',min(i+4,len(qa)),flush=True)
    with (W/'qwen_json_records.jsonl').open('w') as f:
        for q in qa:f.write(json.dumps(q,ensure_ascii=False)+'\n')
    d=pd.DataFrame(qa);d.groupby('mode').agg(cases=('exact','size'),schema=('valid_schema','mean'),value_unit=('value_unit','mean'),cited_exact=('exact','mean')).to_csv(W/'qwen_json_metrics.csv')
    write(W/'qwen_json_summary.json',dict(model='Qwen/Qwen3-1.7B',revision=json.loads((OUT/'qwen/base_model_source.json').read_text())['revision'],runtime='original BF16, CPU, SDPA, greedy',cases=len(d),modules=d.group.nunique(),schema=d.valid_schema.mean(),value_unit=d.value_unit.mean(),cited_exact=d.exact.mean(),seconds=time.time()-start))
if __name__=='__main__':main()
