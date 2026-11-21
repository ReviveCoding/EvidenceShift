"""Speculative greedy generation. Accept a drafted token only if the BF16 argmax matches it."""
from pathlib import Path
from collections import Counter
import re,json,os
import torch,numpy as np
from stream_decode import Shards,weights,block,greed
def drafts(tok,queries,archives):
    templates=[]
    for raw in archives:
        s=raw['response'].strip()
        try:d=json.loads(s)
        except ValueError:continue
        if not isinstance(d,dict) or set(d)!={'value','unit','source'}:continue
        if d['value'] is None:templates.append((s,None));continue
        pat=re.sub(r'("value"\s*:\s*)[-.\dEe+]+',r'\g<1>VAL',s)
        pat=re.sub(r'("unit"\s*:\s*)"[^"]+"',r'\g<1>UNIT',pat)
        pat=re.sub(r'("source"\s*:\s*)"[^"]+"',r'\g<1>SRC',pat)
        if all(k in pat for k in ('VAL','UNIT','SRC')):templates.append((pat,True))
    templates=Counter(templates)
    allseq=[]
    for q in queries:
        vals={'null'};units={'"A.h"','"[A.h]"','null'};sources={'null'}
        for r in q['chunks']:
            vals.update(re.findall(r'["\x27]\s*:\s*([-+.\dEe]+)',r['text']))
            sources.update(map(json.dumps,[r['label'],r['name']]))
        vals.update(str(float(i)) for i in list(vals) if i!='null')
        candidates={}
        for (pat,has),weight in templates.items():
            if has:
                for v in vals:
                    for u in units:
                        for s in sources:
                            t=pat.replace('VAL',v).replace('UNIT',u).replace('SRC',s)
                            candidates[t]=max(candidates.get(t,0),weight)
            else:candidates[pat]=weight
        for spaces in [None,2]:
            s=json.dumps({'value':None,'unit':None,'source':None},indent=spaces);candidates[s]=6
        texts=list(candidates);enc=tok(texts,add_special_tokens=False)['input_ids']
        allseq.append([(ids+[151645],candidates[s]) for s,ids in zip(texts,enc)])
    return allseq
def propose(seq,prefix,maximum):
    # Once syntax diverges, search shorter suffixes. The verifier determines every returned token.
    pred=list(prefix);pro=[]
    for _ in range(maximum):
        out=Counter()
        for s,w in seq:
            if len(s)>len(pred) and s[:len(pred)]==pred:out[s[len(pred)]]+=w
        if not out:
            for span in range(min(8,len(pred)),0,-1):
                key=pred[-span:]
                for s,w in seq:
                    for j in range(span,len(s)):
                        if s[j-span:j]==key:out[s[j]]+=w
                if out:break
        if not out:break
        a=out.most_common(1)[0][0]
        if a in [151645,151643]:break
        pro.append(a);pred.append(a)
    return pro
@torch.inference_mode()
def verify(tok,texts,queries,root,cachepath,archive,progress_path,encoded=None):
    torch.set_num_threads(min(4,len(os.sched_getaffinity(0))))
    r=Shards(root)
    if encoded is None:
        inputs=tok(texts,return_tensors='pt',padding=True,add_special_tokens=False)
        orig=inputs.input_ids;valid=inputs.attention_mask.bool()
    else:orig,valid=encoded
    b,lp=orig.shape
    histories=[json.loads(s) for s in archive.read_text().splitlines()]
    trie=drafts(tok,queries,histories);sz=(b,8,lp+64,128)
    cachepath=Path(cachepath)
    for j in range(28):
        for prefix in 'kv':assert (cachepath/(prefix+str(j))).stat().st_size==np.prod(sz)*2
    generated=[[] for _ in range(b)];done=np.zeros(b,bool);trace=[]
    if progress_path.exists():
        saved=json.loads(progress_path.read_text());generated=saved['generated'];done=np.asarray(saved['done'],bool);trace=saved['trace']
    while not done.all():
        offsets=[];preds=[];groups={}
        for i in range(b):
            if done[i]:continue
            gg=generated[i];pro=propose(trie[i],gg,min(10,63-len(gg)))
            offsets.append(lp-1+len(gg));preds.append(pro)
            groups.setdefault((lp-1+len(gg),len(pro)+1),[]).append((i,pro))
        chunks=[]
        for (offset,l),members in groups.items():
            ids=[i for i,_ in members];pos=torch.tensor([int(valid[i].sum())-1+len(generated[i]) for i in ids])[:,None]+torch.arange(l)
            x=torch.tensor([[generated[i][-1] if generated[i] else int(orig[i,-1]),*p] for i,p in members])
            v=torch.cat((valid[ids],torch.ones(len(ids),offset+l-lp,dtype=torch.bool)),dim=1)
            mask=(torch.arange(offset+l)[None,:]<=torch.arange(offset,offset+l)[:,None])[None,None,:,:]&v[:,None,None,:]
            chunks.append([np.array(ids),r.embedding(x),pos,mask,offset,l,members])
        for j in range(28):
            W=weights(r,j);K=np.memmap(cachepath/('k'+str(j)),mode='r+',dtype='<u2',shape=sz);V=np.memmap(cachepath/('v'+str(j)),mode='r+',dtype='<u2',shape=sz)
            for c in chunks:
                c[1]=block(c[1],W,c[2],c[3],K,V,c[4],c[0])
            del W,K,V
        allh=torch.cat([c[1].reshape(-1,2048) for c in chunks]);arg=greed(r,allh).tolist();nxt=0;new=0
        for ids,h,pos,mask,off,l,members in chunks:
            for i,draft in members:
                verdict=arg[nxt:nxt+l];nxt+=l
                for k,t in enumerate(verdict):
                    if t in [151645,151643]:done[i]=True;break
                    generated[i].append(t);new+=1
                    if len(generated[i])==64:done[i]=True;break
                    if k==len(draft) or t!=draft[k]:break
        trace.append(dict(round=len(trace)+1,verified_tokens=new,complete=int(done.sum())))
        print('verified',trace[-1],flush=True)
        temp=progress_path.with_suffix('.tmp');temp.write_text(json.dumps({'trace':trace,'generated':generated,'done':done.tolist()}));temp.replace(progress_path)
    return [tok.decode(s,skip_special_tokens=True) for s in generated]
