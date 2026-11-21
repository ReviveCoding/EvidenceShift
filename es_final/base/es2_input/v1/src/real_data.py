"""As-of forecasting on cell-held-out NASA aging and randomized use records."""
import io, zipfile, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.ensemble import HistGradientBoostingRegressor
from common import RAW, WORK, RESULT, write_json, digest
from grid import Tables

SPLIT={"B0005":"TRAIN","B0006":"TRAIN","RW3":"TRAIN","RW4":"TRAIN",
       "B0007":"DEV","RW5":"DEV","B0018":"TEST","RW6":"TEST"}
CUTOFF={"B0005":2.7,"B0006":2.5,"B0007":2.2,"B0018":2.5}
TIMES=(300,900,1500,2100)
FEATURE=["t","ah","v","i60","i300","temp","v_slope","previous_cap","cutoff","variable","aging","v0"]
def load_inner(z, name):
    return zipfile.ZipFile(io.BytesIO(z.read(next(n for n in z.namelist() if name in n))))

def stream():
    with zipfile.ZipFile(RAW/"aging.zip") as a, load_inner(a,"FY08Q4") as z:
        for cell,cutoff in CUTOFF.items():
            obj=loadmat(io.BytesIO(z.read(cell+'.mat')),simplify_cells=True)[cell]['cycle']
            for s in obj:
                if s['type']!='discharge':continue
                d=s['data']; time=np.asarray(d['Time']); current=-np.asarray(d['Current_measured'])
                yield cell,"aging_CC",cutoff,time,current,np.asarray(d['Voltage_measured']),np.asarray(d['Temperature_measured'])
    with zipfile.ZipFile(RAW/"randomwalk.zip") as z:
        for cell in ('RW3','RW4','RW5','RW6'):
            name=next(n for n in z.namelist() if n.endswith('/'+cell+'.mat'))
            steps=loadmat(io.BytesIO(z.read(name)),simplify_cells=True)['data']['step']
            random_steps=[]
            def as_series(parts):
                a=[np.concatenate([np.atleast_1d(s[k]) for s in parts]) for k in ('time','current','voltage','temperature')]
                return (a[0]-a[0][0],*a[1:])
            for step in steps:
                tag=step['comment']
                if tag in ('discharge (random walk)','rest (random walk)'):
                    random_steps.append(step);continue
                if random_steps:
                    yield cell,"random_walk",3.2,*as_series(random_steps)
                    random_steps=[]
                if tag=='reference discharge':yield cell,"RW_reference",3.2,*as_series([step])
            if random_steps:yield cell,"random_walk",3.2,*as_series(random_steps)

def prepare():
    fixtures=[]; episodes=[]; caps={}; indices={}
    for cell,protocol,cut,time,i,v,temp in stream():
        indices[cell]=indices.get(cell,0)+1; name=f'{cell}-{indices[cell]:04d}'
        time,i,v,temp=[np.asarray(q,float).ravel() for q in (time,i,v,temp)]
        valid=np.isfinite(time+i+v+temp);time,i,v,temp=[q[valid] for q in (time,i,v,temp)]
        if len(time)<3:continue
        valid=np.r_[True,np.diff(time)>0];time,i,v,temp=[q[valid] for q in (time,i,v,temp)]
        loaded=np.where(i>.15)[0]
        if not len(loaded):continue
        a,b=loaded[0],loaded[-1]+1
        time,i,v,temp=[q[a:b] for q in (time,i,v,temp)]; time=time-time[0];i=np.maximum(i,0)
        if len(time)<3:continue
        hit=np.flatnonzero((v<=cut+1e-8)&(i>.15))
        event=bool(len(hit)); idx=int(hit[0]) if event else len(time)-1
        end=time[idx]
        if event and idx and v[idx-1]>cut and v[idx]<v[idx-1]:
            end=time[idx-1]+(time[idx]-time[idx-1])*(v[idx-1]-cut)/(v[idx-1]-v[idx])
        ah=np.r_[0,np.cumsum((i[1:]+i[:-1])*.5*np.diff(time)/3600)]
        cap=float(np.interp(end,time,ah))
        prior=caps.get(cell,2.0)   # nominal 2 Ah before any historical completed reference
        episodes.append((name,cell,SPLIT[cell],protocol,event,float(end),cap,cut))
        for target in TIMES:
            if target>=end:continue
            j=np.searchsorted(time,target,side='right')-1
            if j<2:continue
            now=time[j]; sixty=time>=now-60; three=time>=now-300; past=time<=now
            a60=sixty&past; a300=three&past; lo=np.flatnonzero(a300)[0]
            slope=(v[j]-v[lo])/max(1.,now-time[lo])
            # Fixed as-of indices; the last sampled voltage, never a future-interpolated voltage.
            i60=float(i[a60].mean()); i300=float(i[a300].mean())
            future_t=now+300
            v_future=float(np.interp(future_t,time,v)) if future_t<=end else np.nan
            fixtures.append(dict(id=name,cell=cell,split=SPLIT[cell],protocol=protocol,event=event,
                landmark=target,t=now,ah=ah[j],v=v[j],i60=i60,i300=i300,temp=temp[j],v_slope=slope,
                previous_cap=prior,cutoff=cut,variable=int(protocol=='random_walk'),aging=int(protocol=='aging_CC'),
                v0=v[0],target_s=end-now,voltage_300=v_future))
        if event and protocol!='random_walk' and .3<cap<3.0: caps[cell]=cap
    d=pd.DataFrame(fixtures)
    e=pd.DataFrame(episodes,columns=['id','cell','split','protocol','event','duration_s','capacity_ah','cutoff'])
    e.to_csv(RESULT/'real_discharge_inventory.csv.gz',index=False)
    d.to_pickle(WORK/'real_landmarks.pkl')
    print("NASA records",e.groupby(['split','protocol']).event.agg(['count','sum']).to_dict(),flush=True)
    return d,e

def fit_model(x,y,loss='squared_error',quantile=None):
    model=HistGradientBoostingRegressor(loss=loss,quantile=quantile,max_iter=100,max_leaf_nodes=15,
        min_samples_leaf=18,l2_regularization=1,early_stopping=False,random_state=17)
    return model.fit(x,y)

def main():
    d,e=prepare(); maps=Tables()
    train=(d.split=='TRAIN')&d.event
    x=d[FEATURE]; y=d.target_s.to_numpy()
    d['quantile_GBDT']=fit_model(x[train],y[train],'quantile',.5).predict(x).clip(0,20000)
    lo=fit_model(x[train],y[train],'quantile',.05).predict(x); hi=fit_model(x[train],y[train],'quantile',.95).predict(x)
    d['q05']=np.maximum(np.minimum(lo,hi),0);d['q95']=np.maximum(lo,hi)
    d['voltage_slope']=np.clip((d.v-d.cutoff)/np.maximum(-d.v_slope,1e-5),0,14400)
    d['coulomb_prior']=np.clip((d.previous_cap-d.ah)*3600/np.maximum(d.i300,.25),0,14400)
    soc=np.clip(1-d.ah/d.previous_cap,.04,1.0); current=d.i300.clip(.5,4.5)
    # Convert circuit model discharge duration to the empirical capacity of the most recent past reference.
    full=maps('circuit',np.ones(len(d)),current,d.temp,d.cutoff)
    raw=maps('circuit',soc,current,d.temp,d.cutoff)
    d['ProgPy_circuit']=np.clip(raw*d.previous_cap/(np.maximum(full,3)*current/3600),0,14400)
    soc_after=(soc-current*300/(3600*d.previous_cap)).clip(.04,1)
    vnow=maps('circuit_v60',soc,current,d.temp)
    vnext=maps('circuit_v60',soc_after,current,d.temp)
    d['circuit_v300']=np.clip(d.v+vnext-vnow,1.9,4.3)
    vtrain=(d.split=='TRAIN')&d.voltage_300.notna()
    d['gbdt_v300']=fit_model(x[vtrain],d.loc[vtrain,'voltage_300']).predict(x)
    # Locked-horizon Brier. Censored before 900 s with unknown event status contributes no label.
    # A separate probability model is trained on observed indicators; all features are as-of.
    horizon=900
    known=d.event|(d.target_s>=horizon); label=(d.event&(d.target_s<=horizon)).astype(int)
    from sklearn.ensemble import HistGradientBoostingClassifier
    m=HistGradientBoostingClassifier(max_iter=75,max_leaf_nodes=12,min_samples_leaf=20,early_stopping=False,random_state=17).fit(x[known&(d.split=='TRAIN')],label[known&(d.split=='TRAIN')])
    d['risk_900']=m.predict_proba(x)[:,1]; d['brier900']=np.where(known,(d.risk_900-label)**2,np.nan)
    rows=[]
    for (sp,pr),a in d.groupby(['split','protocol']):
        for cell,g in [('all',a),*list(a.groupby('cell'))]:
            done=g[g.event]
            for method in ['voltage_slope','coulomb_prior','quantile_GBDT','ProgPy_circuit']:
                er=done[method]-done.target_s
                vo=g[g.voltage_300.notna()]
                vhat={'ProgPy_circuit':'circuit_v300','quantile_GBDT':'gbdt_v300'}.get(method)
                rows.append(dict(split=sp,protocol=pr,cell=cell,method=method,landmarks=len(g),eod_observed=len(done),cycles=g.id.nunique(),
                    mae_seconds=float(er.abs().mean()),rmse_seconds=float(np.sqrt(np.mean(er**2))),
                    coverage90=float(((done.q05<=done.target_s)&(done.target_s<=done.q95)).mean()) if method=='quantile_GBDT' else None,
                    width90_seconds=float((done.q95-done.q05).mean()) if method=='quantile_GBDT' else None,
                    brier900=g.brier900.mean() if method=='quantile_GBDT' else None,brier_n=int(g.brier900.notna().sum()) if method=='quantile_GBDT' else None,
                    voltage300_rmse=float(np.sqrt(np.mean((vo[vhat]-vo.voltage_300)**2))) if vhat else None,voltage300_n=len(vo) if vhat else None))
    pd.DataFrame(rows).to_csv(RESULT/'real_metrics.csv',index=False)
    d.to_csv(RESULT/'real_predictions.csv.gz',index=False,float_format='%.8g')
    cap=e[(e.split=='TRAIN')&e.event&(e.protocol!='random_walk')].capacity_ah
    write_json(RESULT/'real_sources.json',dict(aging_sha256=digest(RAW/'aging.zip'),randomwalk_sha256=digest(RAW/'randomwalk.zip'),
         split=SPLIT,censored=int((~e.event).sum()),n_episodes=len(e),confirmed=int(e.event.sum()),landmarks=len(d),
         train_capacity_ah_quantiles=np.quantile(cap,[.05,.25,.5,.75,.95]).tolist(),
         training_cell_capacities={k:g.capacity_ah.quantile([.1,.5,.9]).tolist() for k,g in e[(e.split=='TRAIN')&e.event&(e.protocol!='random_walk')].groupby('cell')}))
    print('real complete',len(d),len(e),flush=True)
if __name__=='__main__':main()
