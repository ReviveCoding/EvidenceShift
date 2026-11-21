from data import *
from borrow import *
from neural import bank,prep,predset,Model,shuffle,SEEDS,MODES
import torch,time,json,joblib
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from pathlib import Path
OUT=HERE/'out';LO=HERE/'locks';NI=OUT/'net';NI.mkdir(exist_ok=True)
def errs(d,p):
 ok=d.event.to_numpy();return float(pd.Series(abs(d.target_s.to_numpy()[ok]-p[ok])).groupby(d.cell.to_numpy()[ok]).mean().mean())
def runnet(mode,seed,epoch,b,leave='all'):
 dd,w,x,y,ma=b;d=LO/'neural'/f'{mode}_{seed}_{leave}';sc=[np.asarray(v,dtype='f') for v in json.loads((d/'scale.json').read_text())]
 if mode.startswith('shuffled'):w=shuffle(w)
 ts=prep(w,x,y,ma,sc);m=Model(mode);m.load_state_dict(torch.load(d/f'{epoch}.pt',weights_only=True));return predset(m,ts,dd,sc)
def ordered(rows,source,values):
 pos=pd.MultiIndex.from_frame(source[KEY]).get_indexer(pd.MultiIndex.from_frame(rows[KEY]));assert (pos>=0).all();return values[pos]
def selectmode(mode):
 fp=LO/'neural'/f'{mode}_97_all'/'dev36.npz'
 if not all((LO/'neural'/f'{mode}_{seed}_all'/'dev36.npz').exists() for seed in SEEDS):return False
 path=LO/(mode+'_choice.json')
 if path.exists():return True
 f=bank(F) if mode=='state15' else None;d0=load(V);d=pd.read_pickle(OUT/'nasa_base.pkl');d=d[d.panel=='V2'].reset_index(drop=True);vals={};scls={}
 for e in [12,36]:
  preds=[]
  for seed in SEEDS:
   p=np.load(LO/'neural'/f'{mode}_{seed}_all'/f'dev{e}.npz')['pr'];p=ordered(d,d0,p)
   if mode=='state15':
    fp=runnet(mode,seed,e,f);a=np.quantile(fp[:,2:4],[.25,.5,.75],axis=0);sc=(a[2]-a[0]).clip(1e-6)
    scls[f'{seed}_{e}']=[a[1].tolist(),sc.tolist()]
    pred=borrow(d,coords=(p[:,2:4]-a[1])/sc)[0]
   else:pred=p[:,0]
   preds.append(pred)
  vals[e]=errs(d,np.mean(preds,axis=0))
 winner=min(vals,key=lambda e:(vals[e],e));path.write_text(json.dumps(dict(epoch=winner,dev=vals,state_scalers=scls),indent=2));print(mode,winner,flush=True);return True
def predictm(mode,tag,cells):
 choice=json.loads((LO/(mode+'_choice.json')).read_text());epoch=choice['epoch']
 path=NI/(tag+'_'+mode+'.npz')
 if path.exists() and (NI/(tag+'_'+mode+'_timing.json')).exists():return
 size=2 if tag=='external' else 8
 groups=[cells[i:i+size] for i in range(0,len(cells),size)];parts=[];keys=[];tim=[]
 for group in groups:
  b=bank(group)
  if len(b[0])==0:continue
  keys.append(b[0][KEY]);pr=[]
  for seed in SEEDS:
   t=time.perf_counter();pr.append(runnet(mode,seed,epoch,b));tim.append((time.perf_counter()-t,len(b[0])))
  parts.append(np.stack(pr))
 allp=np.concatenate(parts,axis=1);keys=pd.concat(keys,ignore_index=True)
 sort=keys.sort_values(KEY).index.to_numpy();tmp=NI/(path.stem+'_'+str(os.getpid())+'.tmp.npz');np.savez_compressed(tmp,pr=allp[:,sort,:]);tmp.replace(path);(NI/(tag+'_'+mode+'_timing.json')).write_text(json.dumps(tim))
def infer_task(arg):
 mode,tag,cells=arg
 while not selectmode(mode):time.sleep(5)
 predictm(mode,tag,cells)
def inference(tag):
 from concurrent.futures import ProcessPoolExecutor
 from basefit import allcells
 cells=allcells(tag=='external')
 with ProcessPoolExecutor(2) as pool:list(pool.map(infer_task,[(m,tag,cells) for m in MODES]))
def oofstate():
 e=json.loads((LO/'state15_choice.json').read_text())['epoch'];d=pd.read_pickle(OUT/'nasa_base.pkl');d=d[d.panel=='F6'].reset_index(drop=True)
 allv=[]
 for seed in SEEDS:
  vals=[];keys=[]
  for c in F:
   p=LO/'neural'/f'state15_{seed}_{c}'/f'dev{e}.npz'
   while not p.exists():time.sleep(5)
   vals.append(np.load(p)['pr']);keys.append(load([c])[KEY])
  allv.append(ordered(d,pd.concat(keys,ignore_index=True),np.concatenate(vals)))
 np.savez_compressed(NI/'oof_state15.npz',pr=np.stack(allv))
def richwave(cells):
    """Summarize three causal waveform windows at each observed landmark."""
    keys, features = [], []
    for cell in cells:
        rows, wave = load([cell], True)
        if rows.empty:
            continue
        keys.append(rows[KEY])
        ends = rows.landmark.to_numpy() // 10
        episodes = rows.wi.to_numpy()
        cell_features = np.empty((len(rows), 45))
        for end in np.unique(ends):
            positions = np.flatnonzero(ends == end)
            for offset in range(0, len(positions), 256):
                batch = positions[offset:offset + 256]
                prefix = wave[episodes[batch], :end + 1, :3]
                prefix[:, :, 2] = np.nan_to_num(prefix[:, :, 2], nan=28.32155)
                for j, width in enumerate((7, 31, 212)):
                    window = prefix[:, -width:]
                    duration = max(1, (window.shape[1] - 1) * 10)
                    slope = (window[:, -1] - window[:, 0]) / duration
                    cell_features[batch, 15*j:15*(j+1)] = np.concatenate((
                        window.mean(axis=1), window.std(axis=1), window.min(axis=1),
                        window.max(axis=1), slope,
                    ), axis=1)
        features.append(cell_features)
    if not features:
        return pd.DataFrame(columns=KEY), np.empty((0, 45))
    return pd.concat(keys, ignore_index=True), np.vstack(features)

if __name__=='__main__':
 if sys.argv[1]=='infer':inference(sys.argv[2])
 elif sys.argv[1]=='oof':oofstate()
