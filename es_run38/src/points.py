from data import *
from borrow import borrow,scaled
from collections import defaultdict,deque
import time
OUT=HERE/'out';LO=HERE/'locks';NI=OUT/'net'
def simple(d):
 names=[x for x in ['es','xgb','rf','xgb_physics','xgb_pht','xgb_residual','rf_physics','rf_pht','rf_residual','lstm','electrochem','coulomb'] if x in d];raw=d[names].to_numpy();shr=raw.copy();full=raw.copy()
 result={k:d.coulomb.to_numpy().copy() for k in ['e06','e07','protocol_last','median5']};ct=np.zeros(len(d))
 for _,ix in d.groupby('cell',sort=False).indices.items():
  g=d.iloc[ix];runs=list(g.groupby('id',sort=False).indices.values());t0=(g.issued.to_numpy() if 'issued' in g and g.issued.notna().all() else g.id.str.rsplit('-',n=1).str[-1].astype(int).to_numpy());end=g.released.to_numpy() if 'released'in g and g.released.notna().all() else t0+.5
  release=sorted(runs,key=lambda a:(end[a[0]],a[0]));j=0
  bank=defaultdict(lambda:deque(maxlen=64));history=defaultdict(lambda:deque(maxlen=5));pro=defaultdict(lambda:deque(maxlen=5))
  y=g.target_s.to_numpy();ev=g.event.to_numpy();ii=g.i300.to_numpy();lm=g.landmark.to_numpy();pr=g.protocol.to_numpy()
  for rr in runs:
   while j<len(release) and end[release[j][0]]<=t0[rr[0]]:
    for k in release[j]:
     bank[lm[k]].append(k)
     if ev[k]:history[lm[k]].append(y[k]);pro[lm[k],pr[k]].append(y[k])
    j+=1
   for k in rr:
    pos=ix[k];vals=history[lm[k]];pv=pro[lm[k],pr[k]]
    if vals:result['e06'][pos]=vals[-1];result['median5'][pos]=np.median(vals)
    if pv:result['e07'][pos]=np.median(pv);result['protocol_last'][pos]=pv[-1]
    a=np.asarray(bank[lm[k]],int);near=a[abs(ii[a]-ii[k])<=1];a=near if len(near)>=8 else a;a=a[ev[a]];ct[pos]=len(a)
    if len(a)>=4:
     delta=np.median(y[a,None]-raw[ix[a]],axis=0);full[pos]=np.maximum(0,raw[pos]+delta);shr[pos]=np.maximum(0,raw[pos]+len(a)/(len(a)+8)*delta)
 for i,k in enumerate(names):result[k+'__full']=full[:,i];result[k+'__shrink']=shr[:,i]
 result['old_prior']=ct;return pd.DataFrame(result)
def pairquant(z,w):
 out=np.zeros((len(z),3))
 for n in range(0,len(z),512):
  sl=slice(n,n+512);a=z[sl];b=w[sl];rank=np.argsort(a,axis=1);v=np.take_along_axis(a,rank,axis=1);cw=np.take_along_axis(b,rank,axis=1).cumsum(1);sw=cw[:,-1,None]
  for j,t in enumerate([.1,.5,.9]):out[sl,j]=v[np.arange(len(v)),np.argmax(cw>=t*sw,axis=1)]
 return out
def keynet(tag,m,d):
 key=NI/(tag+'_'+m+'.npz')
 if not key.exists():raise FileNotFoundError(key)
 a=np.load(key)['pr'];assert a.shape[1]==len(d);return a
def state(d, pr, mode='state15', tag='', archive=False, scaler=None):
    choice = json.loads((LO / (mode + '_choice.json')).read_text())
    epoch = choice['epoch']
    train_coords = None
    if scaler is None and mode != 'state15':
        train_mask = pd.read_pickle(OUT / 'nasa_base.pkl').panel.to_numpy() == 'F6'
        with np.load(NI / ('nasa_' + mode + '.npz')) as source:
            train_coords = source['pr'][:, train_mask, 2:4]

    predictions, stats, values, weights, donor_ids = [], [], [], [], []
    for index, seed in enumerate((17, 42, 97)):
        coords = pr[index, :, 2:4]
        if scaler is not None:
            coords = scaler[index]
        elif mode == 'state15':
            center, spread = choice['state_scalers'][f'{seed}_{epoch}']
            coords = (coords - np.asarray(center)) / spread
        else:
            coords = scaled(train_coords[index], coords)
        pred, support, extra = borrow(d, coords=coords, save=archive)
        predictions.append(pred)
        if archive:
            stats.append(support)
            values.append(extra[0])
            weights.append(extra[1])
            donor_ids.append(extra[2])

    seeds = np.stack(predictions)
    forecast = seeds.mean(axis=0)
    if not archive:
        return forecast, None, seeds
    support = np.mean(stats, axis=0)
    z = np.concatenate(values, axis=1)
    w = np.concatenate(weights, axis=1) / len(predictions)
    qt = pairquant(z, w)
    empty = ~(w.sum(axis=1) > 0)
    qt[empty] = forecast[empty, None]
    np.savez_compressed(OUT / (tag + '_donors.npz'), ids=np.stack(donor_ids), weight=np.stack(weights))
    mean = np.sum(w * z, axis=1)
    sd = np.sqrt(np.maximum(0, np.sum(w * (z - mean[:, None])**2, axis=1)))
    return forecast, np.column_stack((support[:, 0], support[:, 1], support[:, 4],
                                      qt[:, 0], qt[:, 2], sd)), seeds

def fitcharge(d):
 n=pd.read_pickle(OUT/'nasa_base.pkl');ft=n[n.panel=='F6']
 def prep(d):return [np.column_stack([d.t/900,np.zeros(len(d))]),np.column_stack([d.ah/d.previous_cap,np.zeros(len(d))]),np.column_stack([d.oldprogress,np.zeros(len(d))])]
 return [scaled(a,b) for a,b in zip(prep(ft),prep(d))]
def core(tag):
 d=pd.read_pickle(OUT/(tag+'_base.pkl')).reset_index(drop=True);pr=keynet(tag,'state15',d)
 d=pd.concat([d,simple(d)],axis=1);out={}
 for name,m in [('e08',0),('e08_qsame',1),('e09',2),('e10',3),('qdonor_only',4),('idonor_only',5),('same_time_ratio',6),('same_time_add',7),('xgb_same_bank',9)]:
  out[name],s,_=borrow(d,m)
  if name=='e08':out['identity_error']=s[:,5]
  if name=='e10':out['eligible']=s[:,0]
 for name,co in zip(['e11','e12','e13'],fitcharge(d)):out[name]=borrow(d,coords=co)[0]
 for width in [.175,.70]:out['cond_width_'+str(width)]=borrow(d,width=width)[0]
 for i in range(1,21):out['perm'+str(i)]=borrow(d,8,perm=i)[0]
 p,ss,seeds=state(d,pr,tag=tag,archive=True);out['P1']=p
 for j,nam in enumerate(['history','unique_support','effective_support','zlo','zhi','candidate_sd']):out[nam]=ss[:,j]
 for j,seed in enumerate([17,42,97]):out['P1_s'+str(seed)]=seeds[j]
 scale=json.loads((LO/'state15_choice.json').read_text())
 for name,cap,delay in [('cap0',0,0),('cap1',1,0),('cap4',4,0),('cap19',19,0),('delay1',64,1),('delay3',64,3),('only_u',64,0),('only_p',64,0)]:
  sub=[]
  for j,seed in enumerate([17,42,97]):
   med,div=scale['state_scalers'][f"{seed}_{scale['epoch']}"];co=(pr[j,:,2:4]-med)/div
   if name=='only_u':co[:,1]=0
   if name=='only_p':co[:,0]=0
   sub.append(borrow(d,coords=co,cap=cap,delay=delay)[0])
  out[name]=np.mean(sub,axis=0)
 d=pd.concat([d,pd.DataFrame(out)],axis=1);d.to_pickle(OUT/(tag+'_point.pkl'));return d
def extras(tag):
 if (OUT/(tag+'_extras.pkl')).is_file() and (LO/'dense_hgb.joblib').is_file():return
 from neural import MODES
 from stages import richwave
 import joblib
 d=pd.read_pickle(OUT/(tag+'_point.pkl')).reset_index(drop=True);res={}
 for m in MODES:
  pr=keynet(tag,m,d)
  if m in ['state14','aux','moment','free','slow','fast']:
   res[m]=state(d,pr,m)[0]
  else:res[m]=pr[:,:,0].mean(0)
  for j,k in enumerate([17,42,97]):res[m+'_head'+str(k)]=pr[j,:,0]
  if pr.shape[2]>2:
   res[m+'_u']=pr[:,:,2].mean(0);res[m+'_p']=pr[:,:,3].mean(0);res[m+'_voltage']=pr[:,:,4].mean(0);res[m+'_M']=pr[:,:,1].mean(0)
 cells=d.cell.drop_duplicates().tolist();kk,features=richwave(cells)
 pi=pd.MultiIndex.from_frame(kk).get_indexer(pd.MultiIndex.from_frame(d[KEY]));features=features[pi]
 from basefit import mat,mdl
 feat=np.column_stack([mat(d,28.32155),features]);path=LO/'dense_hgb.joblib'
 if tag=='nasa':
  sel=(d.panel=='F6')&d.event;model=mdl(n=200).fit(feat[sel],np.log(d.loc[sel,'target_s']));joblib.dump(model,path)
 else:model=joblib.load(path)
 res['dense_hgb']=np.exp(model.predict(feat))
 path=(OUT/(tag+'_extras.pkl')).resolve();tmp=path.with_suffix('.writing'+str(os.getpid()));pd.concat([d[KEY],pd.DataFrame(res)],axis=1).to_pickle(tmp);tmp.replace(path)
if __name__=='__main__':
 globals()[sys.argv[1]](sys.argv[2])
