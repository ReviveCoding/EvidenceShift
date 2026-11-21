import sys,os,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parents[1];BASE=Path(os.environ.get('ES_BASE',HERE.parent/'base')).resolve();RAW=Path(os.environ.get('EVIDENCESHIFT_RAW',HERE.parent/'raw')).resolve()
def out(name):
    d=HERE/'results'/name;d.mkdir(parents=True,exist_ok=True);return d
def output(d,p):d.to_csv(p,index=False,float_format='%.12g')
import re,datetime,shutil,tempfile
def docs():
    backend=os.environ.get('ES_TEXT_BACKEND','checked_bf16')
    from transformers import AutoTokenizer
    def day(stamp):return datetime.datetime.fromtimestamp(stamp,datetime.timezone.utc).date().isoformat()
    dest=out('documents');orig=BASE/'es3_run/results/documents'
    pp=json.loads((orig/'capacity_sources.json').read_text())
    pp=sorted(pp,key=lambda g:hashlib.sha256(('json-eval'+g['group']).encode()).hexdigest())
    rng=np.random.default_rng(9286033);qs=[]
    for j,g in enumerate(pp[8:]):
        old,new=g['records'];dist=pp[j%8]['records'][1]
        for mode in ['old','current','future_only','missing']:
            asof=day(old['asof'] if mode in ['old','future_only'] else new['asof'])
            recs={'old':[old,new,dist],'current':[old,new,dist],'future_only':[new,dist],'missing':[dist]}[mode]
            recs=[recs[i] for i in rng.permutation(len(recs))]
            gold={k:None for k in ['value','unit','source']}
            if mode in ['old','current']:
                target=(old if mode=='old' else new)
                gold=dict(value=target['value'],unit=target['unit'],source='S'+str(recs.index(target)+1))
            module=Path(old['path']).stem
            chunks=[{'name':Path(r['path']).stem,'date':day(r['asof']),'text':r['text'],'label':'S'+str(i+1)} for i,r in enumerate(recs)]
            snippets='\n'.join(f"{r['label']} | parameter set={r['name']} | effective={r['date']} | {r['text']}" for r in chunks)
            prompt=f'What is nominal cell capacity for parameter set {module} as of {asof}? Use the latest eligible record for that exact set. Reply with only a JSON object with keys value, unit, source. Use a number, the unit exactly as printed inside square brackets, and the supporting S label. If the requested source is absent or later than the date, return {{"value":null,"unit":null,"source":null}}.\nRecords:\n'+snippets
            qs.append(dict(module=module,mode=mode,date=asof,chunks=chunks,prompt=prompt,gold=gold))
    tok=AutoTokenizer.from_pretrained(str(RAW/'qwen_hf'),local_files_only=True);tok.padding_side='left'
    texts=[tok.apply_chat_template([{'role':'system','content':'Extract the requested fact from the supplied release records. Respect the requested effective date.'},{'role':'user','content':q['prompt']}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for q in qs]
    null={'value':None,'unit':None,'source':None};rows=[]
    pat=re.compile(r'Nominal cell capacity\s*\[([^\]]+)\]["\x27]\s*:\s*([+\-\d.eE]+)')
    scratch=Path(os.environ.get('ES_TEXT_WORK',HERE.parent/'text_work'))
    scratch.mkdir(exist_ok=True,parents=True)
    if backend=='prepare':
        enc=tok(texts,padding=True,add_special_tokens=False)
        prepared={'ids':enc['input_ids'],'mask':enc['attention_mask'],'queries':qs,'texts':texts}
        (scratch/'inputs.json').write_text(json.dumps(prepared))
        return
    transcript=json.loads((scratch/'greedy.json').read_text());ids=transcript['generated']
    assert len(ids)==len(qs) and all(transcript['done'])
    decoded=[tok.decode(s,skip_special_tokens=True) for s in ids]
    (dest/'decoding_trace.json').write_text(json.dumps({'rounds':transcript['trace'],'identity':json.loads((scratch/'identity.json').read_text()),'tokens_no_eos':sum(map(len,ids))},indent=2))
    for i,(q,raw) in enumerate(zip(qs,decoded,strict=True)):
            q['response']=raw.strip();q['generated_token_ids']=ids[i]
            def parse(s):
                try:return json.loads(s)
                except (ValueError,TypeError):return None
            direct=parse(raw);normalized=parse(re.sub(r'^\s*`{3}(?:json)?\s*|\s*`{3}\s*$','',raw,flags=re.I))
            eligible=[c for c in q['chunks'] if c['name']==q['module'] and c['date']<=q['date']]
            def value(r):
                m=pat.search(r['text']) if r else None
                return dict(value=float(m[2]),unit=m[1],source=r['label']) if m else null
            resolved=value(max(eligible,key=lambda c:c['date']) if eligible else None)
            meta=value(max((c for c in q['chunks'] if c['name']==q['module']),key=lambda c:c['date'],default=None))
            for arm,v in [('Qwen_raw',direct),('fence_normalized',normalized),('validated_abstain',normalized if normalized==resolved else null),('validated_parser_fallback',normalized if normalized==resolved else resolved),('parser',resolved),('metadata_latest',meta),('always_abstain',null)]:
                schema=isinstance(v,dict) and set(v)==set(null)
                rows.append(dict(module=q['module'],mode=q['mode'],arm=arm,schema=schema,exact=v==q['gold'],value_unit=schema and (v['value'],v['unit'])==(q['gold']['value'],q['gold']['unit']),false_assertion=schema and v['value'] is not None and v!=q['gold']))
            print('generated',i+1,flush=True)
    (dest/'backend.json').write_text(json.dumps({'backend':backend,'cases':len(qs),'max_new_tokens':64,'model':'Qwen3-1.7B','revision':'70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'}))
    with (dest/'prompts_responses.jsonl').open('w') as f:
        for q in qs:f.write(json.dumps(q,ensure_ascii=False)+'\n')
    rows=pd.DataFrame(rows);output(rows,dest/'scoring.csv')
    output(rows.groupby(['arm','mode']).mean(numeric_only=True).reset_index(),dest/'by_mode.csv')
    output(rows.groupby('arm').mean(numeric_only=True).reset_index(),dest/'summary.csv')
def agents():
    from paths_es import num,write
    import agent,torch
    torch.set_num_threads(1);dest=out('agent');q=dest/'qwen';q.mkdir(exist_ok=True)
    shutil.copy(BASE/'es3_run/results/qwen/qwen_states.npz',q)
    agent.Q=q;agent.OUT=dest
    write(dest/'numeric_lock.json',{'design_power':{'n_final':6000}})
    num.SPEC['simulation']['seeds']['FINAL']=9286513
    agent.main()
if __name__=='__main__':{'docs':docs,'agents':agents}[sys.argv[1]]()
