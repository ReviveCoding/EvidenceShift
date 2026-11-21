"""Memory-bounded external inference using frozen forward functions and the original two-file groups."""
from pathlib import Path
import sys,os,ctypes,gc,tempfile
sys.path.insert(0,str(Path.cwd()/'es_run38/src'))
from stages import *
from basefit import allcells
tag='external';assert (HERE/'external_lock.json').exists();listed=sys.argv[1:] or MODES
modes=[m for m in listed if not (NI/(tag+'_'+m+'_timing.json')).is_file()];cells=allcells(True);groups=[cells[i:i+2] for i in range(0,len(cells),2)]
tmp=Path(tempfile.gettempdir())/'es38_inference_chunks';tmp.mkdir(exist_ok=True)
def clear():
 gc.collect()
 try:ctypes.CDLL(None).malloc_trim(0)
 except AttributeError:pass
indices=list(range(len(groups)))
if os.getenv('ES38_GROUP_REVERSE'):indices=list(reversed(indices[5:]))
for u in indices:
 group=groups[u]
 todo=[m for m in modes if not (tmp/f'{m}_{u}.npz').exists()]
 if not todo:continue
 bank1=bank(group);keys=bank1[0][KEY]
 if not len(keys):
  (tmp/f'empty_{u}').touch();continue
 keys.to_pickle(tmp/f'keys_{u}.pkl')
 for m in todo:
  path=tmp/f'{m}_{u}.npz';e=json.loads((LO/(m+'_choice.json')).read_text())['epoch'];t=time.perf_counter();a=np.stack([runnet(m,s,e,bank1) for s in SEEDS]);el=time.perf_counter()-t
  ti=path.with_suffix(f'.{os.getpid()}.part.npz');np.savez_compressed(ti,pr=a,runtime=el);ti.replace(path)
  del a;clear()
 del bank1;clear();print('group',u+1,len(groups),','.join(group),flush=True)
if os.getenv('ES38_GROUP_REVERSE'):sys.exit(0)
for m in modes:
 if (NI/(tag+'_'+m+'_timing.json')).is_file():continue
 arrays=[];keys=[];tim=[]
 for u in range(len(groups)):
  if (tmp/f'empty_{u}').is_file():continue
  with np.load(tmp/f'{m}_{u}.npz') as z:arrays.append(z['pr']);tim.append([float(z['runtime']),arrays[-1].shape[1]])
  keys.append(pd.read_pickle(tmp/f'keys_{u}.pkl'))
 rows=pd.concat(keys,ignore_index=True);sort=rows.sort_values(KEY).index.to_numpy();a=np.concatenate(arrays,axis=1);p=NI/f'{tag}_{m}.npz';t=p.with_suffix('.grouped.npz');np.savez_compressed(t,pr=a[:,sort,:]);t.replace(p);(NI/f'{tag}_{m}_timing.json').write_text(json.dumps(tim))
print('ready',','.join(modes),flush=True)
