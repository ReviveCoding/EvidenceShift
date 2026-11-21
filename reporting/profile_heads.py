from pathlib import Path
import sys,time
path=Path.cwd();sys.path.insert(0,str(path/'es_run38/src'));from basefit import *
d=load(F);z=d[d.event&(d.Q>0)&(d.Ibar>0)];med,store=joblib.load(LOCK/'heads.joblib');x=mat(z,med)
heads_=[('time100',100,np.log(z.target_s)),('time200',200,np.log(z.target_s)),('Q',100,np.log(z.Q)),('I',100,np.log(z.Ibar)),('terminal',100,np.log(z.terminal))]
ret=[]
for i,(n,it,y) in enumerate(heads_):
 t=time.perf_counter();m=mdl(n=it).fit(x,y);t1=time.perf_counter()-t;val=m.predict(x[:64]);assert np.max(abs(val-store[i].predict(x[:64])))<1e-9
 traces=[]
 for j in range(120):
  t=time.perf_counter_ns();m.predict(x[j:j+1]);dt=(time.perf_counter_ns()-t)/1e6
  if j>=20:traces.append(dt)
 leaves=sum(int(q.nodes['is_leaf'].sum()) for level in m._predictors for q in level)
 ret.append([n,it,leaves,len(z),t1,np.median(traces),np.quantile(traces,.95)])
pd.DataFrame(ret,columns=['head','trees','leaves','fit_rows','rebuild_s','p50_ms','p95_ms']).to_csv(OUT/'tables/HGB_fit_cost.csv',index=False)
