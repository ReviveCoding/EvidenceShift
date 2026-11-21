from data import *
from borrow import borrow,scaled
from scipy.optimize import lsq_linear
from scipy.signal import lfilter
import joblib
O=HERE/'out';L=HERE/'locks'
def signals(d):
 arrays=[]
 for c,sub in d.groupby('cell',sort=False):
  origin,w=load([c],True);pos=pd.MultiIndex.from_frame(origin[KEY]).get_indexer(pd.MultiIndex.from_frame(sub[KEY]));assert (pos>=0).all()
  ee=origin.wi.to_numpy()[pos];tt=sub.landmark.to_numpy()//10
  curr=w[:,:,1].copy()
  out=[]
  for tau in [30,90,300,900]:
   decay=np.exp(-10/tau);smooth=lfilter([1-decay],[1,-decay],curr,axis=1)+curr[:,0,None]*decay**(np.arange(curr.shape[1])+1)
   out.append(smooth[ee,tt])
  arrays.append(pd.DataFrame(np.stack(out,axis=1),index=sub.index))
 return pd.concat(arrays).sort_index().to_numpy()
def rc(tag):
 d=pd.read_pickle(O/(tag+'_base.pkl'));ar=signals(d)
 def design(i):return np.c_[np.ones(len(d)),(d.temp.fillna(28.32155)-25)/10,-d.ah/d.previous_cap,-ar[:,i],-d.i60]
 if tag=='nasa':
  tr=(d.panel=='F6')&d.event;best=1e4
  for i in range(4):
   x=design(i)[tr];mdl=lsq_linear(x,d.v.to_numpy()[tr],bounds=([2.7,-1.,0.,0.,0.],[4.6,1.,2.,1.,1.]))
   val=np.mean((x@mdl.x-d.v.to_numpy()[tr])**2)
   if val<best:best=val;idx=i;coeff=mdl.x
  co=np.c_[d.ah/d.previous_cap,ar[:,idx]*coeff[3]];qq=np.quantile(co[tr],[.25,.5,.75],axis=0)
  lock={'index':idx,'tau_s':[30,90,300,900][idx],'coef':coeff.tolist(),'center':qq[1].tolist(),'scale':np.maximum(qq[2]-qq[0],1e-8).tolist()};(L/'RC.json').write_text(json.dumps(lock))
 else:lock=json.loads((L/'RC.json').read_text())
 co=np.c_[d.ah/d.previous_cap,ar[:,lock['index']]*lock['coef'][3]]
 out=borrow(d,coords=(co-lock['center'])/lock['scale'])[0];pd.DataFrame(dict(P1_RC=out)).to_pickle(O/(tag+'_RC.pkl'))
def electro(tag):
 sys.path.insert(0,str(BASE/'es_standard/src'));import electrochem_baseline as ec
 ec.WORK=HERE/'cache';d=pd.read_pickle(O/(tag+'_base.pkl'));out={};audit=[]
 for j,name in enumerate(ec.NAMES):
  dcap=np.asarray(np.round(d.previous_cap.to_numpy()*4).clip(2,10)*900 if j==2 else np.full(len(d),7600.))
  fo=np.empty(len(d));stat=np.empty(len(d),np.int32);q=np.clip(1-d.ah.to_numpy()/d.previous_cap.to_numpy(),.004,.996);am=d.i300.to_numpy().clip(.25);T=d.temp.fillna(28.32155).to_numpy();v=d.v.to_numpy()
  for cap in np.unique(dcap):
   ix=np.flatnonzero(dcap==cap);model=ec.nasa(float(cap))
   for ids in np.array_split(ix,int(np.ceil(len(ix)/1600))):
    x=ec.initial(model,q[ids],am[ids],T[ids],v[ids],j>0);val,st=ec.simulate(model,x,am[ids],4);fo[ids]=np.where(st==3,d.coulomb.to_numpy()[ids],val);stat[ids]=st
   ids=ix[np.linspace(0,len(ix)-1,min(3,len(ix)),dtype=int)]
   x=ec.initial(model,q[ids],am[ids],T[ids],v[ids],j>0);f2,s2=ec.simulate(model,x,am[ids],2)
   for ii,z,n2 in zip(ids,f2,s2):audit.append([name,ii,fo[ii],z,n2])
  out[name]=fo;out[name+'_status']=stat
 pd.DataFrame(out).to_pickle(O/(tag+'_electro.pkl'));pd.DataFrame(audit,columns=['model','row','dt4','dt2','status2']).to_csv(O/(tag+'_electro_checks.csv'),index=False)
if __name__=='__main__':
 for a in sys.argv[2:]:globals()[a](sys.argv[1])
