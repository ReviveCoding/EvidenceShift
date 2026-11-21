"""Past-only landmark forecasting, endpoint calibration and paired input-error experiments."""
import hashlib
import numpy as np, pandas as pd, torch
from torch import nn
from scipy.stats import gamma
from sklearn.model_selection import LeaveOneGroupOut
from study import V1,WORK,OUT,write
from real_data import FEATURE,fit_model
from external_data import features

def matrix_history(d):
    cols=['ah','v','i60','i300','temp','v_slope','previous_cap','cutoff','variable','aging','v0']
    grouped=d.groupby('id',sort=False)[cols]
    first=grouped.transform('first')
    return np.stack([grouped.shift(lag).fillna(first).to_numpy('float32') for lag in [3,2,1,0]],axis=1)

def progress(d,train):
    torch.set_num_threads(1)
    seq=matrix_history(d);ref=float((d.t+d.target_s)[train & ~d.variable.astype(bool)].median())
    frac=(d.t/(d.t+d.target_s)).to_numpy('float32'); ids=np.flatnonzero(train)
    def fit(ix,ev):
        torch.manual_seed(407); mu=seq[ix].mean((0,1));scale=seq[ix].std((0,1)).clip(1e-6)
        enc=nn.LSTM(seq.shape[-1],16,batch_first=True);head=nn.Linear(16,1)
        opt=torch.optim.Adam([*enc.parameters(),*head.parameters()],lr=.005)
        rng=np.random.default_rng(407)
        def forward(batch):
            h=enc(torch.from_numpy((seq[batch]-mu)/scale))[0][:,-1]
            return head(h).flatten().sigmoid()
        for epoch in range(12):
            for batch in np.array_split(rng.permutation(ix),max(1,len(ix)//192)):
                loss=(forward(batch)-torch.from_numpy(frac[batch])).square().mean()
                opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():return np.concatenate([forward(a).numpy() for a in np.array_split(ev,max(1,len(ev)//1024))])*ref
    result=np.empty(len(d));splits=LeaveOneGroupOut()
    for tr,ev in splits.split(ids,groups=d.cell.iloc[ids]):result[ids[ev]]=fit(ids[tr],ids[ev])
    other=np.flatnonzero(~train);result[other]=fit(ids,other)
    return result,ref

def gamma_inputs(d,mom):
    a=d.i300.to_numpy(); positive=np.maximum(.15,a)
    pop=np.where(d.variable,mom[1][0],mom[0][0]);sig=np.where(d.variable,mom[1][1],mom[0][1])
    mean=.7*positive+.3*pop
    cv=np.clip((.65*sig+.35*np.abs(d.i60.to_numpy()-a))/mean,.06,1.2)
    shape=1/cv**2;scale=mean/shape
    remaining=np.maximum(.01,d.previous_cap-d.ah)*3600
    return np.column_stack([np.clip(remaining/gamma.ppf(q,shape,scale=scale),0,20000) for q in [.95,.5,.05]])
def matrix(d,mom):
    return np.column_stack([d[FEATURE],d.ProgPy_circuit,gamma_inputs(d,mom)])
def part(s):
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:4],'big')%3
def proper(y,l,u):
    return u-l+20*np.maximum(l-y,0)+20*np.maximum(y-u,0)
def main():
    old=pd.read_csv(V1/'results/real_predictions.csv.gz')
    ext=pd.read_pickle(WORK/'external.pkl')
    d=pd.concat([old,ext],ignore_index=True).sort_values(['cell','id','landmark']).reset_index(drop=True)
    d=features(d)
    train=((d.split=='TRAIN')&d.event).to_numpy();dev=((d.split=='DEV')&d.event).to_numpy()
    y=d.target_s.to_numpy();direct=np.asarray(d[FEATURE]);pht,ref=progress(d,train)
    def mdl(x,target=y,loss='quantile',q=.5,idx=train):
        return fit_model(x[idx],target[idx],loss,q)
    prev=d.groupby('id')[['ah','t']].diff()
    rate=(prev.ah*3600/prev.t).replace([np.inf,-np.inf],np.nan)
    mom=[]
    for var in [0,1]:
        z=rate[train&(d.variable==var)&(rate>.05)&(rate<8)]
        mom.append([float(z.mean()),float(z.std())])
    x=matrix(d,mom);physics=d.ProgPy_circuit.to_numpy();gamma_mid=gamma_inputs(d,mom)[:,1]
    model0=mdl(direct);f_dir=mdl(x);res=mdl(x,y-physics)
    clip=lambda a:np.clip(a,0,20000)
    med=clip(model0.predict(direct));fitted=clip(physics+res.predict(x))
    pht1=clip(mdl(np.column_stack([direct,pht])).predict(np.column_stack([direct,pht])))
    proxy=direct.copy();proxy[:,0]=pht
    pht_only=clip(mdl(proxy).predict(proxy))
    preds={'clock_only':med,'clock_plus_PHT':pht1,'PHT_replaces_clock':pht_only,'circuit':physics,'gamma_median':gamma_mid,
           'coulomb':d.coulomb_prior.to_numpy(),'direct_same_features':clip(f_dir.predict(x)),'physics_residual':fitted}
    lo=clip(mdl(direct,q=.05).predict(direct));hi=clip(mdl(direct,q=.95).predict(direct));lo,hi=np.minimum(lo,hi),np.maximum(lo,hi)
    groups=d.id.map(part).to_numpy();a,b,c=[dev&(groups==i) for i in range(3)]
    alts=np.column_stack([physics,gamma_mid,preds['coulomb'],preds['direct_same_features'],fitted])
    weights={};outL=np.zeros(len(d));outU=np.zeros(len(d))
    for g in [0,1]:
        m=a&(d.variable==g)
        weights[g]=1/np.maximum(30,np.abs(alts[m]-y[m,None]).mean(axis=0));weights[g]/=weights[g].sum()
        k=(d.variable==g).to_numpy()
        outL[k]=np.maximum(lo[k,None]-alts[k],0)@weights[g];outU[k]=np.maximum(alts[k]-hi[k,None],0)@weights[g]
    L=clip(lo-outL);U=clip(hi+outU)
    edge=np.column_stack([direct,med,L,U,outL,outU,hi-lo,physics-med,fitted-med])
    def adjust(base,target,q):return mdl(edge,target-base,q=q,idx=b).predict(edge)
    abcL=np.minimum(med,np.maximum(L,L+np.clip(adjust(L,y,.05),0,(U-L)*.5)))
    abcU=np.maximum(med,np.minimum(U,U+np.clip(adjust(U,y,.95),-(U-L)*.5,0)))
    # Use the original endpoints as support when the median is outside the baseline interval.
    abcL=np.clip(abcL,L,U);abcU=np.clip(abcU,abcL,U)
    dl=clip(lo+adjust(lo,y,.05));du=clip(hi+adjust(hi,y,.95))
    ints={'base':(lo,hi),'inflated':(L,U),'ABC':(abcL,abcU),'direct_edges':(np.minimum(dl,du),np.maximum(dl,du))}
    shifts={}
    for key,(ll,uu) in list(ints.items()):
        left=np.quantile(ll[c]-y[c],.95,method='higher');right=np.quantile(y[c]-uu[c],.95,method='higher')
        el=clip(ll-left);eu=clip(uu+right);ints[key+'_cal']=(np.minimum(el,eu),np.maximum(el,eu));shifts[key]=[left,right]
    d['physical_time']=pht
    for k,p in preds.items():d[k]=p
    for k,(ll,uu) in ints.items():d['L_'+k]=ll;d['U_'+k]=uu
    point_rows=[];interval_rows=[];masks={}
    for panel in ['TEST','EXT3','EXT1']:
        sel=d.split==panel
        masks[(panel,'all','all')]=sel
        for cell in sorted(d.cell[sel].unique()):masks[(panel,cell,'all')]=sel&(d.cell==cell)
        for protocol in sorted(d.protocol[sel].unique()):masks[(panel,'all',protocol)]=sel&(d.protocol==protocol)
    for (split,cell,protocol),mask in masks.items():
        k=(mask&d.event).to_numpy()
        if not k.any():continue
        for name,p in preds.items():
            err=p[k]-y[k]; point_rows.append(dict(split=split,cell=cell,protocol=protocol,arm=name,n=k.sum(),cycles=d.id[k].nunique(),mae=np.abs(err).mean(),rmse=np.sqrt(np.mean(err**2)),bias=err.mean()))
        for name,(ll,uu) in ints.items():
            yy=y[k];l=ll[k];u=uu[k];intersection=np.minimum(l,yy)
            pre=np.divide(intersection,l,out=np.ones_like(l),where=l>0);rec=intersection/yy
            ff=2*intersection/np.maximum(l+yy,1e-10)
            interval_rows.append(dict(split=split,cell=cell,protocol=protocol,arm=name,n=len(yy),coverage=np.mean((l<=yy)&(yy<=u)),width=np.mean(u-l),interval_score=proper(yy,l,u).mean(),below=np.mean(yy<l),above=np.mean(yy>u),service_precision=pre.mean(),service_recall=rec.mean(),service_f1=ff.mean()))
    pd.DataFrame(point_rows).to_csv(OUT/'forecast_point.csv',index=False)
    pd.DataFrame(interval_rows).to_csv(OUT/'forecast_interval.csv',index=False)
    external=d.split.isin(['EXT1','EXT3','TEST']);ev=d[external].copy().reset_index(drop=True)
    raw=ev.copy();rng=np.random.default_rng(24413);fault=rng.random(len(ev))<.25
    stressed=ev.copy();sign=rng.choice([-1,1],fault.sum())
    stressed.loc[fault,'i60']+=2.0*sign;stressed.loc[fault,'v']+=.23*sign
    output=[];byrow={}
    for condition,data in [('clean',raw),('injected',stressed)]:
        for repair in [False,True]:
            data=data.copy()
            if repair:
                vi=(data.v-data.v0-300*data.v_slope).abs()>.30
                ii=(data.i60-data.i300).abs()>1.10
                last=data.groupby('id').v.shift().fillna(data.v0)
                data.loc[vi,'v']=np.clip(last[vi]+300*data.v_slope[vi],data.cutoff[vi],4.25)
                data.loc[ii,'i60']=data.i300[ii]
            data=features(data)
            for correct in [False,True]:
                p=clip(data.ProgPy_circuit+res.predict(matrix(data,mom))) if correct else clip(model0.predict(data[FEATURE].to_numpy()))
                byrow[f'D_{condition}_{int(repair)}_{int(correct)}']=p
                for panel in ['EXT3','EXT1','TEST']:
                    sel=(data.split==panel)&data.event
                    for cell in ['all',*sorted(data.cell[sel].unique())]:
                        k=sel if cell=='all' else sel&(data.cell==cell)
                        err=np.asarray(p)[k]-data.target_s[k]
                        output.append(dict(split=panel,cell=cell,condition=condition,repair=repair,correction=correct,n=k.sum(),mae=err.abs().mean(),bias=err.mean(),faults=(fault&k).sum()))
    for name,arr in byrow.items():ev[name]=arr
    ev['injected']=fault
    ev[['id','cell','split','protocol','event','landmark','target_s','physical_time',*preds,*['L_'+z for z in ints],*['U_'+z for z in ints],'injected',*byrow]].to_csv(OUT/'forecast_predictions.csv.gz',index=False,float_format='%.8g')
    pd.DataFrame(output).to_csv(OUT/'factorial_repair.csv',index=False)
    censor=[]
    for key,g in ev.groupby(['split','cell','protocol']):
        known=g.event|(g.target_s>=900);knownpos=g.event&(g.target_s<=900)
        v=g.loc[known]
        pred=v.physics_residual<=900
        censor.append(dict(split=key[0],cell=key[1],protocol=key[2],landmarks=len(g),unique_histories=g.id.nunique(),observed_prefixes=int(g.event.sum()),known_900=int(known.sum()),observed_by_900=int(knownpos.sum()),threshold_error=np.mean(pred!=knownpos[known]) if len(v) else None,
            censored_lower_bound_violation=int(((~g.event)&(g.physics_residual<g.target_s)).sum())))
    pd.DataFrame(censor).to_csv(OUT/'censoring.csv',index=False)
    write(OUT/'forecast_fit.json',dict(reference_seconds=ref,training_landmarks=int(train.sum()),dev_cycle_groups=[d.id[m].nunique() for m in [a,b,c]],dev_landmarks=[int(m.sum()) for m in [a,b,c]],gamma_moments=mom,weights={g:v.tolist() for g,v in weights.items()},edge_calibration=shifts,train_cells=sorted(d.cell[train].unique()),test_cells=sorted(ev.cell.unique())))
    print('complete',len(ev),flush=True)
if __name__=='__main__':main()
