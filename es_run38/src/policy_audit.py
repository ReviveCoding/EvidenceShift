from typed_policy import *
import ctypes as ct
from scipy.stats import binomtest
lib=ct.CDLL(str(HERE/'cache/policy_tree.so')).solve;lib.argtypes=[ct.c_int,ct.c_int,*([ct.c_void_p]*4)];lib.restype=None
for h in [1,3]:
 n=600;d=generate(h,n,271002,.5);data=np.ascontiguousarray(np.stack([d[k] for k in ['work','deadline','nom','rc']],axis=-1))
 out=np.zeros((n,5));lib(n,h,data.ctypes.data,d['cap'].ctypes.data,d['prior'].ctypes.data,out.ctypes.data)
 pd.DataFrame(out,columns=['finite_tree_value','optimal_query','myopic_query','root_regret','terminal_draws']).assign(asset=np.arange(n)).to_csv(OUT/f'finite_tree_{h}.csv.gz',index=False)
# A separate 128x128 calculation on the first 24 test assets uses prefixes of one 600-root generator, preserving their trajectories.
import typed_policy as tp
original=tp.generate
def first(h,n,s,g):
 ds=original(h,600,s,g);return {k:(v if k=='K' else v[:n]) for k,v in ds.items()}
tp.generate=first
rr=[]
for samples in [32,128]:
 a,j=policy(6,24,271002,DEFAULT,['D02','D05','D07'],f'draw{samples}',True,samples)
 a['samples']=samples;j['samples']=samples;a.to_csv(OUT/f'quadrature_assets_{samples}.csv',index=False);j.to_csv(OUT/f'quadrature_jobs_{samples}.csv.gz',index=False)
rec=ct.CDLL(str(HERE/'cache/policy_tree.so')).recourse
rec.argtypes=[ct.c_int]*4+[ct.c_void_p]*9;rec.restype=None
for h in [1,3]:
 n=600;d=original(h,n,271002,.5);K=d['K'];jobs=np.ascontiguousarray(np.stack([d[k] for k in ['work','deadline','nom','rc']],axis=-1))
 mu=np.zeros((n,2*h));P=np.broadcast_to(np.block([[K,.5*K],[.5*K,.5*K]]),(n,2*h,2*h)).copy();est=d['prior'].copy();var=np.full(n,.21**2);q=d['q'].copy();budget=np.ones(n,np.int32);wait=np.zeros(n);idx=np.arange(n);cost=np.zeros(n);complete=np.zeros(n);eod=np.zeros(n)
 for j in range(h):
  available=[jobs,d['cap'],est,var,mu,P,budget,wait];call=lambda mode,result:rec(n,h,j,mode,*[v.ctypes.data for v in [*available,result]])
  measure=np.zeros(n,np.int32);call(0,measure);nq=measure==1;ni=measure==2;waiting=measure!=0
  gain=var/(var+.033**2);est[nq]=np.clip(est[nq]+gain[nq]*(q[nq]+.033*d['epsQ'][nq,j]-est[nq]),0,d['cap'][nq]);var[nq]*=1-gain[nq]
  kal(mu,P,j+h,d['s'][:,j]+.15*d['epsI'][:,j],.15**2,ni);budget-=waiting;wait[:]=1.05*waiting
  act=np.zeros(n,np.int32);call(1,act)
  c,pr,fa,us=actionloss(q,d['z'][:,j],d['work'][:,j],np.maximum(0,d['deadline'][:,j]-wait),d['nom'][:,j]/60);used=us[idx,act];inc=fa[idx,act]
  cost+=1.2*waiting+20*(1-pr[idx,act])+100*inc+.2*used;complete+=(pr[idx,act]>=1-1e-9)&~inc;eod+=inc
  kal(mu,P,j,d['z'][:,j],1e-9,(act!=2)&(used>0));q=np.clip(q-used+d['rc'][:,j],0,d['cap']);est[:]=np.clip(est-used+d['rc'][:,j],0,d['cap']);var[:]=np.minimum(.3**2,var+.045**2)
 pd.DataFrame(dict(phase='test',h=h,asset=idx,arm='finite_DP',cost=(cost+4*(d['q']-q))/h,complete=complete/h,eod=eod/h,reads=1-budget)).to_csv(OUT/f'finite_continuous_{h}.csv.gz',index=False)
