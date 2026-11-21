"""Apply the frozen point algorithm independently per cell, retaining global donor row IDs."""
from pathlib import Path
import sys,tempfile,gc,time,ctypes
sys.path.insert(0,str(Path.cwd()/'es_run38/src'))
import points as pt
from data import *
outer=HERE/'out';assert (HERE/'external_lock.json').exists()
d=pd.read_pickle(outer/'external_base.pkl');pr=np.load(outer/'net/external_state15.npz')['pr'];root=Path(tempfile.gettempdir())/'es38_point_parts';root.mkdir(exist_ok=True);parts=[]
for cell,ii in d.groupby('cell',sort=False).indices.items():
 a=root/cell;a.mkdir(exist_ok=True);parts.append((a,ii));f=a/'external_point.pkl';assert np.all(np.diff(ii)==1)
 if f.is_file() and (a/'external_donors.npz').is_file():continue
 n=a/'net';n.mkdir(exist_ok=True);old=a/'nasa_base.pkl'
 if not old.is_symlink():old.symlink_to(outer/'nasa_base.pkl')
 d.iloc[ii].reset_index(drop=True).to_pickle(a/'external_base.pkl');np.savez_compressed(n/'external_state15.npz',pr=pr[:,ii]);pt.OUT=a;pt.NI=n
 obj=pt.core('external');assert obj[KEY].equals(d.iloc[ii][KEY].reset_index(drop=True));del obj;gc.collect();ctypes.CDLL(None).malloc_trim(0)
 print(cell,len(ii),flush=True)
ids=np.lib.format.open_memmap(root/'donor_ids.npy',mode='w+',dtype=np.int32,shape=(3,len(d),64,2))
ws=np.lib.format.open_memmap(root/'donor_weights.npy',mode='w+',dtype=np.float32,shape=(3,len(d),64))
frames=[]
for a,ii in parts:
 frames.append(pd.read_pickle(a/'external_point.pkl'))
 with np.load(a/'external_donors.npz') as f:
  block=f['ids'];ok=block>=0;block[ok]+=int(ii[0]);ids[:,ii,:,:]=block;ws[:,ii,:]=f['weight']
p=(outer/'external_donors.npz').resolve();tmp=p.with_suffix('.parts.npz');np.savez_compressed(tmp,ids=ids,weight=ws);tmp.replace(p)
ans=pd.concat(frames,ignore_index=True);assert ans[KEY].equals(d[KEY]);f=(outer/'external_point.pkl').resolve();tmp=f.with_suffix('.parts');ans.to_pickle(tmp);tmp.replace(f)
print('all rows',len(ans),flush=True)
