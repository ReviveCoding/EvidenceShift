from data import *
from points import state
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib,itertools
OUT=HERE/'out';LO=HERE/'locks';W=np.array([.05,.95])
def weights(d):
 c=d.cell.map(d.cell.value_counts()).to_numpy(float);return 1/c
def quant(x,w,p):
 ix=np.argsort(x,kind='stable');c=np.cumsum(w[ix]);return x[ix[min(len(ix)-1,np.searchsorted(c,p*c[-1]))]]
def baseX(d):
 return d[FEAT].fillna({'temp':28.32155}).to_numpy(float)
def extra(d,p):
 return np.column_stack([np.log1p(d.unique_support),np.log1p(d.candidate_sd),abs(d.i60-d.i300),d.missing_temp.astype(float),np.log1p(np.maximum(0,p-d.zlo)),np.log1p(np.maximum(0,d.zhi-p))])
def intscore(y,l,u):return u-l+20*np.maximum(l-y,0)+20*np.maximum(y-u,0)
def anchor(p,l,u):return np.maximum(0,np.minimum(p,l)),np.maximum(p,u)
def alphas(x,b,same,shift=(0.,0.)):
 k=x.shape[1];a=expit(x@b[:k]+shift[0]);v=expit(x@(b[:k] if same else b[k:])+shift[1]);return a,v
def flex(x,b,same,l,u,el,eu,shift=(0.,0.)):
 a,v=alphas(x,b,same,shift);return np.maximum(0,l-a*el),u+v*eu
def fquant(x,y,w,q):
 return HGB(loss='quantile',quantile=q,max_iter=100,max_leaf_nodes=15,min_samples_leaf=18,l2_regularization=1,early_stopping=False,random_state=17).fit(x,y,sample_weight=w/w.mean())
def common(d,p,models):
 x=baseX(d);features=extra(d,p);z=np.column_stack([x,features])
 raw=anchor(p,p+models['qlo'].predict(x),p+models['qhi'].predict(x));rich=anchor(p,p+models['rlo'].predict(z),p+models['rhi'].predict(z))
 fe=(features-models['mu'])/models['sd'];xx=np.column_stack([np.ones(len(d)),np.clip(fe,-12,12)])
 # Candidate times are recentered to the common point when the fixed ES or physical coordinate is used.
 shift=p-d.P1.to_numpy();a=np.maximum(0,raw[0]-(d.zlo.to_numpy()+shift));b=np.maximum(0,d.zhi.to_numpy()+shift-raw[1]);return raw,rich,xx,a,b
def train(d,center,service_fold=False):
 sel=(d.panel=='F6')&d.event;f=d.loc[sel];y=f.target_s.to_numpy();p=f[center].to_numpy();w=weights(f)
 x=baseX(f);ff=extra(f,p);z=np.column_stack([x,ff]);res=y-p
 models=dict(mu=ff.mean(0),sd=ff.std(0).clip(.001))
 for nm,xx in [('q',x),('r',z)]:
  for suff,qt in zip(['lo','hi'],W):models[nm+suff]=fquant(xx,res,w,qt)
 # Out-of-cell base residuals and cross-fitted raw interval endpoints for the learned retraction.
 rawlo=np.zeros(len(f));rawhi=np.zeros(len(f))
 for c in f.cell.unique():
  tr=f.cell.to_numpy()!=c;va=~tr
  ml=fquant(x[tr],res[tr],w[tr],.05);mh=fquant(x[tr],res[tr],w[tr],.95);rawlo[va],rawhi[va]=anchor(p[va],p[va]+ml.predict(x[va]),p[va]+mh.predict(x[va]))
 _,_,xf,_,_=common(f,p,models);shift=p-f.P1.to_numpy();aa=np.maximum(0,rawlo-(f.zlo.to_numpy()+shift));bb=np.maximum(0,f.zhi.to_numpy()+shift-rawhi)
 for name,same in [('shared',True),('separate',False)]:
  def obj(b):
   l,u=flex(xf,b,same,rawlo,rawhi,aa,bb)
   return np.average(intscore(y,l,u),weights=w)/np.median(y)+.01*np.mean(b*b)
  fit=minimize(obj,np.zeros(xf.shape[1]*(1 if same else 2)),method='L-BFGS-B',options={'maxiter':120});models[name]=fit.x
 c=d[d.panel=='C4'];c=c[c.event];pc=c[center].to_numpy();y=c.target_s.to_numpy();wc=weights(c);raw,rich,xc,ac,bc=common(c,pc,models)
 for name,rawpair in [('plain',raw),('rich',rich)]:
  l,u=rawpair;models[name+'_s']=quant(np.maximum(l-y,y-u),wc,.9);models[name+'_tail']=(quant(l-y,wc,.95),quant(y-u,wc,.95))
 cr=[]
 models['shared_offsets']=models['shared']
 for name,same in [('shared',True),('shared_offsets',True),('separate',False)]:
  opts=list(itertools.product([-2.,-1.,0.,1.,2.],repeat=2)) if name!='shared' else [(a,a) for a in [-2.,-1.,0.,1.,2.]]
  opts.append((50.,50.));r=[]
  for sh in opts:
   l,u=flex(xc,models[name],same,*raw,ac,bc,sh);lo=np.average(y<l,weights=wc);hi=np.average(y>u,weights=wc);width=np.average(u-l,weights=wc)
   r.append((max(0.,lo-.05)+max(0.,hi-.05),width,sh));cr.append([center,name,*sh,lo,hi,width])
  models[name+'_bias']=min(r,key=lambda z:(round(z[0],10),z[1],abs(z[2][0])+abs(z[2][1])))[2]
  target=np.average((rich[1]+models['rich_tail'][1])-(rich[0]-models['rich_tail'][0]),weights=wc)
  models[name+'_widthbias']=min(r,key=lambda z:abs(z[1]-target))[2]
 if not service_fold:pd.DataFrame(cr,columns=['point','variant','lo_shift','hi_shift','low_miss','high_miss','width']).to_csv(OUT/('C4_grid_'+center+'.csv'),index=False)
 return models
def selfunion(d,p,raw):
 from collections import defaultdict
 l,u=[a.copy() for a in raw];ret=np.column_stack([l,u])
 for cell,ix in d.groupby('cell',sort=False).indices.items():
  arr=d.iloc[ix];db=defaultdict(list);slices=list(arr.groupby('id',sort=False).indices.values());tim=arr.issued.to_numpy() if 'issued'in arr and arr.issued.notna().all() else arr.id.str.rsplit('-',n=1).str[-1].astype(int).to_numpy();ends=arr.released.to_numpy() if 'released'in arr and arr.released.notna().all() else tim+.5;release=sorted(slices,key=lambda a:ends[a[0]]);j=0
  lm=arr.landmark.to_numpy();ev=arr.event.to_numpy();y=arr.target_s.to_numpy();amp=arr.i300.to_numpy()
  for gr in slices:
   while j<len(release) and ends[release[j][0]]<=tim[gr[0]]:
    for v in release[j]:
     if ev[v]:db[lm[v]].append((amp[v],y[v]-p[ix[v]]))
    j+=1
   for v in gr:
    a=np.array(db[lm[v]][-64:]);t=ix[v]
    if len(a)<19:continue
    close=a[np.abs(a[:,0]-amp[v])<=1];s=close if len(close)>=19 else a;z=np.quantile(s[:,1],[.05,.95])
    ret[t]=max(0,min(l[t],p[t]+z[0])),max(u[t],p[t]+z[1])
 return ret[:,0],ret[:,1]
def apply(d,center,models):
 p=d[center].to_numpy();raw,rich,x,a,b=common(d,p,models);lo,hi=raw;bands={'e21':raw,'e22self':selfunion(d,p,raw),'free':rich,'e24':(np.maximum(0,lo-a),hi+b)}
 for name,r in [('plain',raw),('rich',rich)]:
  s=models[name+'_s'];l,u=models[name+'_tail'];bands['cqr_sym_'+name]=anchor(p,r[0]-s,r[1]+s);bands['cqr_asym_'+name]=anchor(p,r[0]-l,r[1]+u)
 for name,same in [('shared',True),('shared_offsets',True),('separate',False)]:
  bands['e25_'+name]=flex(x,models[name],same,lo,hi,a,b,models[name+'_bias'])
  bands['e25_matchedwidth_'+name]=flex(x,models[name],same,lo,hi,a,b,models[name+'_widthbias'])
 # Same features as the evidence model but no cap on either signed tail correction.
 bands['free_calibrated']=bands['cqr_asym_rich']
 out={}; 
 for k,(l,u) in bands.items():
  assert (np.isfinite(l)&np.isfinite(u)&(u>=p-1e-7)&(l<=p+1e-7)).all();out[k+'_L']=l;out[k+'_U']=u
 return pd.DataFrame(out)
def risk_inputs(d,b,center):
 return np.c_[np.log(np.maximum(d[center],1.e-4)/900),(b.e25_separate_U-b.e25_separate_L)/900,d.i300,d.missing_temp.astype(float)]
def service_lock(d,b,center):
 b=b.copy()
 for cell in F:
  mask=(d.panel=='F6')&(d.cell==cell);held=d[mask];pp=held[center].to_numpy()
  fold=train(d[(d.panel=='C4')|((d.panel=='F6')&~mask)],center,service_fold=True)
  raw,rich,x,a,v=common(held,pp,fold)
  ll,uu=flex(x,fold['separate'],False,*raw,a,v,fold['separate_bias'])
  b.loc[mask,'e25_separate_L']=ll;b.loc[mask,'e25_separate_U']=uu
 sel=(d.panel=='F6')&(d.event|(d.target_s>=900));x=risk_inputs(d,b,center);y=d.target_s.to_numpy()>=900
 mdl=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=350)).fit(x[sel],y[sel]);v=d.panel=='S2';z=d.loc[v];w=weights(z);s=mdl.predict_proba(x[v])[:,1];grid=[]
 for t in np.arange(50,100)/100:
  a=s>=t;acc=w[a].sum()/w.sum();worst=w[a&~y[v]].sum()/w[a].sum() if a.any() else np.nan
  grid.append((acc,worst,t))
 feasible=[g for g in grid if g[0]>0 and g[1]<=.05];th=max(feasible,key=lambda z:(z[0],-z[2]))[2] if feasible else 2.
 pd.DataFrame(grid,columns=['accept','failure_upper','cut']).to_csv(OUT/('S2_grid_'+center+'.csv'),index=False)
 return mdl,th
def prepare_folds(d):
 sel=d.panel=='F6';sub=d[sel].reset_index(drop=True);pr=np.load(OUT/'net/oof_state15.npz')['pr']
 # The retained normalization scales are fit inside each leave-one-cell-out fold.
 e=json.loads((LO/'state15_choice.json').read_text())['epoch']
 from stages import bank,runnet
 scaledco=pr[:,:,[2,3]].copy()
 for c in F:
  other=bank([k for k in F if k!=c]);va=sub.cell.to_numpy()==c
  for j,sd in enumerate([17,42,97]):
   a=runnet('state15',sd,e,other,leave=c)[:,2:4];q=np.quantile(a,[.25,.5,.75],axis=0)
   scaledco[j,va]=(pr[j,va,2:4]-q[1])/(q[2]-q[0]).clip(1e-6)
 p,ss,_=state(sub,pr,tag='F6_oof',archive=True,scaler=scaledco);d.loc[sel,'P1']=p
 for i,k in enumerate(['history','unique_support','effective_support','zlo','zhi','candidate_sd']):d.loc[sel,k]=ss[:,i]
 z=pd.read_pickle(OUT/'es_oof.pkl').set_index(KEY).es_oof.reindex(pd.MultiIndex.from_frame(sub[KEY]));assert z.notna().all();d.loc[sel,'es']=z.to_numpy()
 return d
def main(tag):
 d=pd.read_pickle(OUT/(tag+'_point.pkl'))
 if tag=='nasa':
  if 'candidate_sd' not in d:
   from candidate_moments import fromarchive
   d['candidate_sd']=fromarchive(d,'nasa')
  d=prepare_folds(d);d.to_pickle(OUT/'nasa_interval_input.pkl')
 for center in ['P1','e12','es']:
  fn=LO/('band_'+center+'.joblib')
  if tag=='nasa': models=train(d,center)
  else:models=joblib.load(fn)
  b=apply(d,center,models)
  if tag=='nasa':models['service'],models['threshold']=service_lock(d,b,center);joblib.dump(models,fn)
  b['prob_900']=models['service'].predict_proba(risk_inputs(d,b,center))[:,1];b['service_select']=b.prob_900>=models['threshold']
  pd.concat([d[KEY],b],axis=1).to_pickle(OUT/(tag+'_bands_'+center+'.pkl'))
if __name__=='__main__':main(sys.argv[1])
