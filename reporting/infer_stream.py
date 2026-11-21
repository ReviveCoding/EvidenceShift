"""Run exactly the frozen forward passes in their original 192-discharge blocks."""
from pathlib import Path
import sys,os,tempfile,ctypes,gc,json,time
sys.path.insert(0,str(Path.cwd()/'es_run38/src'))
from stages import *
from basefit import allcells
assert (HERE/'external_lock.json').is_file()
modes=[m for m in sys.argv[1:] if not (NI/f'external_{m}_timing.json').is_file()]
root=Path(tempfile.gettempdir())/'es38_inference_chunks';root.mkdir(exist_ok=True)
groups=[allcells(True)[u:u+2] for u in range(0,len(allcells(True)),2)]
mods={};scalers={};keys={}
for m in modes:
 e=json.loads((LO/f'{m}_choice.json').read_text())['epoch']
 for s in SEEDS:
  path=LO/'neural'/f'{m}_{s}_all';txt=(path/'scale.json').read_text();key=(m.startswith('shuffled'),txt);keys[m,s]=key;scalers[key]=[np.asarray(v,dtype='f') for v in json.loads(txt)]
  model=Model(m);model.load_state_dict(torch.load(path/f'{e}.pt',weights_only=True));model.eval();mods[m,s]=model
def clear():
 gc.collect();ctypes.CDLL(None).malloc_trim(0)
for u,group in enumerate(groups):
 need=[m for m in modes if not (root/f'{m}_{u}.npz').exists()]
 if not need:continue
 b=bank(group);d,w,x,y,valid=b
 if d.empty:
  (root/f'empty_{u}').touch();del b,d,w,x,y,valid;clear();continue
 kp=root/f'keys_{u}.pkl';kr=kp.with_suffix(f'.{os.getpid()}.tmp');d[KEY].to_pickle(kr);kr.replace(kp)
 results={(m,s):[] for m in need for s in SEEDS};rng=np.random.default_rng(117);ti=time.perf_counter()
 for lo in range(0,len(w),192):
  hi=min(lo+192,len(w));sel=d.wi.between(lo,hi-1);dd=d[sel].copy();dd['wi']-=lo;ws=w[lo:hi].copy()
  if any(n.startswith('shuffled') for n in need):
   for a in ws:
    for l,h in [(0,31),(31,91),(91,151),(151,211)]:
     ix=np.flatnonzero(a[l:h,8]>0)+l
     if len(ix)>1:a[ix,:3]=a[rng.permutation(ix),:3]
  batch={}
  for m in need:
   for s in SEEDS:
    key=keys[m,s];sc=scalers[key]
    if key not in batch:batch[key]=prep(ws if key[0] else w[lo:hi],x[lo:hi],y[lo:hi],valid[lo:hi],sc)
    results[m,s].append(predset(mods[m,s],batch[key],dd,sc))
  del batch
 for m in need:
  ar=np.stack([np.concatenate(results[m,s]) for s in SEEDS]);assert ar.shape[1]==len(d)
  path=root/f'{m}_{u}.npz';tmp=path.with_suffix(f'.{os.getpid()}.stream.npz');np.savez_compressed(tmp,pr=ar,runtime=(time.perf_counter()-ti)/len(need));tmp.replace(path)
  if u==len(groups)-1:
   e=json.loads((LO/f'{m}_choice.json').read_text())['epoch']
   reference=runnet(m,17,e,b);delta=float(abs(ar[0]-reference).max());assert delta<1e-5
   (OUT/'tables'/f'inference_equivalence_{m}.json').write_text(json.dumps({'group':group,'rows':len(d),'max_abs':delta}))
 del b,d,w,x,y,valid,results;clear();print('completed',u+1,len(groups),flush=True)
for m in modes:
 if (NI/f'external_{m}_timing.json').is_file():continue
 arrays=[];parts=[];tim=[]
 for u in range(len(groups)):
  if (root/f'empty_{u}').exists():continue
  with np.load(root/f'{m}_{u}.npz') as z:arrays.append(z['pr']);tim.append([float(z['runtime']),arrays[-1].shape[1]])
  parts.append(pd.read_pickle(root/f'keys_{u}.pkl'))
 a=np.concatenate(arrays,axis=1);d=pd.concat(parts,ignore_index=True);ix=d.sort_values(KEY).index.to_numpy();p=NI/f'external_{m}.npz';q=p.with_suffix('.stream.npz');np.savez_compressed(q,pr=a[:,ix]);q.replace(p);(NI/f'external_{m}_timing.json').write_text(json.dumps(tim))
