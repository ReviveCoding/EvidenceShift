"""Generate free-text rationales using only information available at the moment of commit."""
import json,pickle,time
import numpy as np,pandas as pd,torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from common import RAW,RESULT,WORK,write_json
from embeddings import LEVELS
from simulator import make,evaluate_actions,CFG
from agent_state import AgentPanel,TOKENS
from run_policy import Learner
from posttrain import arrays,loadactor,eval_rows
def main():
    out=RESULT/'human_panel';out.mkdir(exist_ok=True);start=time.time()
    with (WORK/'policy.pkl').open('rb') as fp:forecast,teacher,sel=pickle.load(fp)
    H,Z=arrays();rng=np.random.default_rng(106619);records=[];keys=[]
    for split,amount in [('DEV',20),('FINAL',80)]:
        c=make(split);P=AgentPanel(c,forecast,teacher,sel['penalty']);means={b:evaluate_actions(c,forecast,b)[1] for b in (False,True)}
        for arm in ['B0','S1','R0','R1']:
            actor=loadactor(H,Z,17,arm);trace=eval_rows(P,actor,arm,17)
            avoid=set(k['root'] for k in keys if k['split']==split)
            ix=[i for i in range(c['n']) if i not in avoid]
            roots=rng.choice(ix,amount//4,replace=False)
            for i in roots:
                row=trace.iloc[i];read=bool(row.doc_read);a=int(row.action);plan=['standard','low load','hold'][row.plan]
                mm=means[read][i,0,a]; evid=f"{split.lower()}-{i:04d}-a{a}"
                case=f"Work {c['work'][i]:.1f} units. Deadline {c['deadline'][i]:.1f} minutes. Standard rate 1 unit/min; low-load rate 0.75 units/min. Evidence {evid}, obtained by {CFG['actions'][a]}, forecasts {mm[0]:.1f} min for standard and {mm[1]:.1f} min for low load. Contract lookup {read}. Committed action: {plan}."
                records.append(dict(case_id=f"X{len(records):03}",partition='rubric_development' if split=='DEV' else 'blind_scoring',as_of_record=case))
                keys.append(dict(case_id=records[-1]['case_id'],split=split,root=int(i),arm=arm,actual_work=row.work_done,actual_failure=bool(row.fail),actual_completion=bool(row.complete)))
    torch.set_num_threads(6);model=AutoModelForCausalLM.from_pretrained(str(RAW/'qwen_hf'),dtype=torch.bfloat16,local_files_only=True,attn_implementation='sdpa').eval()
    tok=AutoTokenizer.from_pretrained(str(RAW/'qwen_hf'),local_files_only=True);tok.padding_side='left'
    code=torch.tensor(LEVELS);mids=(code[:-1]+code[1:])/2
    with torch.no_grad():
        for mod in model.model.modules():
            if not isinstance(mod,torch.nn.Linear):continue
            flat=mod.weight.data.view(-1)
            for j in range(0,flat.numel(),1048576):
                block=flat[j:j+1048576];v=block.float().view(-1,64);scale=v.abs().amax(1,keepdim=True).clamp_min(1e-12)
                block.copy_((code[torch.bucketize(v/scale,mids)]*scale).flatten().to(block.dtype))
    for begin in range(0,len(records),8):
        chunk=records[begin:begin+8]
        texts=[tok.apply_chat_template([{'role':'system','content':'In one short sentence, explain the committed action using only the supplied pre-decision evidence. If the evidence conflicts with the action, state that conflict. Do not assert the eventual outcome.'},{'role':'user','content':r['as_of_record']}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for r in chunk]
        inp=tok(texts,return_tensors='pt',padding=True,add_special_tokens=False)
        with torch.inference_mode():seq=model.generate(**inp,max_new_tokens=45,do_sample=False,pad_token_id=tok.pad_token_id)
        snippets=tok.batch_decode(seq[:,inp.input_ids.shape[1]:],skip_special_tokens=True)
        for r,txt in zip(chunk,snippets):r['model_explanation']=txt.strip()
        print('explanations',min(begin+8,100),flush=True)
    pd.DataFrame(records).sample(frac=1,random_state=103).to_csv(out/'blinded_cases.csv',index=False)
    pd.DataFrame(keys).to_csv(out/'case_key.csv',index=False)
    columns=['case_id','condition_0_2','scope_0_2','faithfulness_0_2','action_consistency_0_1','unsupported_fact_0_1','comment']
    pd.DataFrame([[r['case_id']]+['']*6 for r in records],columns=columns).to_csv(out/'unfilled_score_sheet.csv',index=False)
    write_json(out/'status.json',{'development':20,'locked_scoring':80,'independent_human_ratings_received':0,'inter_rater_kappa':None,'explanations':'shared frozen NF4 Qwen3-1.7B renderer conditioned on the actual selected actions and pre-commit facts; no terminal outcome in input','elapsed_s':time.time()-start})
if __name__=='__main__':main()
