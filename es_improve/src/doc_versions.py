import ast, json, re, sys, tarfile
from pathlib import Path
from common_io import ROOT, PRIOR, save, persist, seed
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
NULL=dict(value=None,unit=None,source=None)
VERSIONS=["22.12","23.9","24.1","24.9.0","25.1.0","25.12.2"]
def extract(path):
    vals={}
    with tarfile.open(path) as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".py") or not ("parameters/" in member.name or "parameter_sets/" in member.name):continue
            src=archive.extractfile(member).read().decode()
            try:tree=ast.parse(src)
            except SyntaxError:continue
            for node in ast.walk(tree):
                if not isinstance(node,ast.Dict):continue
                for key,v in zip(node.keys,node.values):
                    if not isinstance(key,ast.Constant) or not isinstance(key.value,str):continue
                    k=re.fullmatch(r"(.+) \[([^\]]+)\]",key.value)
                    if k is None:continue
                    try:value=ast.literal_eval(v)
                    except (ValueError,TypeError,SyntaxError):continue
                    if type(value) not in (int,float) or not np.isfinite(value):continue
                    module=Path(member.name).stem; entry=dict(name=module,field=k[1],unit=k[2],value=value,path=member.name,line=key.lineno,end_line=v.end_lineno,text=' '.join(line.strip() for line in src.splitlines()[key.lineno-1:v.end_lineno]))
                    vals[(module,k[1])]=entry
    return vals
def prep():
    import os
    dm=ROOT/"inputs";meta=json.loads((dm/"pypi_manifest.json").read_text())
    tables={v:extract(dm/meta[v]["filename"]) for v in VERSIONS}
    changes=[];pairs=[]
    for old,new in zip(VERSIONS,VERSIONS[1:]):
        a,b=tables[old],tables[new]
        for k in sorted(a.keys()&b.keys()):
            if (a[k]['value'],a[k]['unit'])!=(b[k]['value'],b[k]['unit']):
                changes.append(dict(module=k[0],field=k[1],old=old,new=new,oldvalue=a[k]['value'],newvalue=b[k]['value'],oldunit=a[k]['unit'],newunit=b[k]['unit']))
                pairs.append((old,new,k,True))
    persist(pd.DataFrame(changes),"documents/release_changes.csv")
    unitcases=[v for v in pairs if tables[v[0]][v[2]]['unit']!=tables[v[1]][v[2]]['unit']]
    candidates=sorted(pairs,key=lambda x:seed(repr(x)));chosen=(unitcases+ [p for p in candidates if p not in unitcases])[:8]
    a,b=tables[VERSIONS[0]],tables[VERSIONS[1]];already={p[2] for p in pairs}
    fixed=sorted((k for k in a.keys()&b.keys() if k not in already and a[k]['unit']==b[k]['unit'] and a[k]['value']==b[k]['value']),key=lambda k:seed(repr(k)))
    mods=set()
    for k in fixed:
        if k[0] in mods:continue
        chosen.append((VERSIONS[0],VERSIONS[1],k,False));mods.add(k[0])
        if len(mods)==4:break
    queries=[];rng=np.random.default_rng(112037)
    for old,new,key,changed in chosen:
        olddate=meta[old]['upload_time_iso_8601'][:10];newdate=meta[new]['upload_time_iso_8601'][:10]
        def rec(k,v):
            d=tables[v][k].copy();d.update(version=v,date=meta[v]['upload_time_iso_8601'][:10]);return d
        near=sorted((k for k in tables[new] if k[0]!=key[0] and k[1]==key[1]),key=lambda k:seed(str(k)))
        other=near[0] if near else next(k for k in fixed if k[0]!=key[0])
        for mode in ['old','current','future_only','missing']:
            rr=[rec(key,old),rec(key,new),rec(other,new)] if mode in ['old','current'] else ([rec(key,new),rec(other,new)] if mode=='future_only' else [rec(other,new)])
            rr=[rr[j] for j in rng.permutation(len(rr))]
            date=olddate if mode in ['old','future_only'] else newdate
            for i,r in enumerate(rr):r['label']='S'+str(i+1)
            gold=NULL.copy()
            if mode in ['old','current']:
                vv=old if mode=='old' else new;t=next(r for r in rr if r['version']==vv and r['name']==key[0])
                gold=dict(value=t['value'],unit=t['unit'],source=t['label'])
            lines='\n'.join(f"{r['label']} | {r['name']} | effective {r['date']} | {r['text']}" for r in rr)
            prompt=f"What is {key[1]} for parameter set {key[0]} as of {date}? Use the latest eligible record for that exact field and set. Return only JSON with value (number), unit (as printed inside square brackets), source (S label). If absent or all later, return "+json.dumps(NULL)+".\nRecords:\n"+lines
            queries.append(dict(module=key[0],field=key[1],mode=mode,changed=changed,date=date,chunks=rr,gold=gold,prompt=prompt))
    tok=AutoTokenizer.from_pretrained(PRIOR/"raw/qwen_hf",local_files_only=True);tok.padding_side="left"
    texts=[tok.apply_chat_template([{'role':'system','content':'Extract a versioned fact from supplied release records. Respect the effective date.'},{'role':'user','content':q['prompt']}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for q in queries]
    t=tok(texts,padding=True,add_special_tokens=False)
    save(dict(queries=queries,texts=texts,ids=t['input_ids'],mask=t['attention_mask']),"work/doc_canonical/inputs.json")
    save(dict(release_pairs=len(VERSIONS)-1,changed_keys=len(changes),unit_changes=len(unitcases),distinct_changed_modules=sorted({c['module'] for c in changes}),n=len(queries)),"results/documents/inventory.json")
def score():
    q=json.loads((ROOT/'work/doc_canonical/inputs.json').read_text())['queries']
    g=json.loads((ROOT/'work/doc_canonical/greedy.json').read_text());assert all(g['done']) and len(q)==len(g['generated'])
    tok=AutoTokenizer.from_pretrained(PRIOR/"raw/qwen_hf",local_files_only=True)
    rows=[];recs=[]
    for r,ids in zip(q,g['generated']):
        raw=tok.decode(ids,skip_special_tokens=True);recs.append(dict(**r,output=raw,tokens=ids))
        try:obj=json.loads(raw.strip())
        except ValueError:obj=None
        def parse_record(c):
            try:n=ast.parse('{'+c['text']+'\n}',mode='eval').body;k=ast.literal_eval(n.keys[0]);v=ast.literal_eval(n.values[0])
            except (SyntaxError,ValueError,IndexError,AttributeError):return None
            m=re.fullmatch(r"(.+) \[([^\]]+)\]",k)
            if m and m[1]==r['field'] and type(v) in (int,float):return dict(value=v,unit=m[2],source=c['label'])
        pool=[(c,parse_record(c)) for c in r['chunks'] if c['name']==r['module']]
        eligible=[(c,t) for c,t in pool if t is not None and c['date']<=r['date']]
        def resolve(items):
            ok=[(c,t) for c,t in items if t is not None];return max(ok,key=lambda x:x[0]['date'])[1] if ok else NULL
        norm=obj.copy() if isinstance(obj,dict) else obj
        if isinstance(norm,dict) and isinstance(norm.get('unit'),str) and re.fullmatch(r'\[[^\]]+\]',norm['unit']):norm['unit']=norm['unit'][1:-1]
        for name,v in dict(raw=obj,unit=norm,eligible_only=obj if eligible else NULL,both=norm if eligible else NULL,parser=resolve(eligible),date_blind=resolve(pool),abstain=NULL).items():
            good=isinstance(v,dict) and set(v)==set(NULL)
            rows.append(dict(module=r['module'],field=r['field'],mode=r['mode'],changed=r['changed'],arm=name,exact=v==r['gold'],value=good and v['value']==r['gold']['value'],unit=good and v['unit']==r['gold']['unit'],source=good and v['source']==r['gold']['source'],false_assertion=good and v['value'] is not None and v!=r['gold']))
    df=pd.DataFrame(rows);persist(df,'documents/scoring.csv');persist(df.groupby(['arm','changed','mode']).agg(n=('exact','size'),exact=('exact','sum'),false_assertions=('false_assertion','sum')).reset_index(),'documents/summary.csv')
    with (ROOT/'results/documents/responses.jsonl').open('w') as f:
        for a in recs:f.write(json.dumps(a)+'\n')
    save(dict(engine='original BF16 Qwen3-1.7B greedy',rounds=g['trace'],tokens=sum(map(len,g['generated']))),'results/documents/decoder.json')
if __name__=='__main__': {'prepare':prep,'score':score}[sys.argv[1]]()
