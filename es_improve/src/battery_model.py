"""Train matched point and interval models with cell-held-out calibration and routing."""
from common_io import *
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import LeaveOneGroupOut
sys.path.insert(0,str(UP/'es3_run/src'))
from external_data import features
from real_data import fit_model,FEATURE
from forecast import gamma_inputs
torch.set_num_threads(1)
B=ROOT/'work/battery'
CONFIG=json.loads((ROOT/'config/protocol.json').read_text())['battery']
CORE=CONFIG['fit_core'];EXTRA=CONFIG['fit_extra'];ROUTE=CONFIG['routing_dev'];CAL=CONFIG['interval_dev'];SELECT=CONFIG['service_select']
def adjusted(d,how,tmedian):
    d=d.copy()
    if 'valid_temp' not in d:d['valid_temp']=d.temp.between(-40,100);d['last_temp']=d.temp.where(d.valid_temp);d['temp_age']=np.where(d.valid_temp,0,86400)
    miss=~d.valid_temp;extra=[]
    if how!='raw':
        d['missing_temp']=miss.astype(float);d['age_temp']=np.log1p(d.temp_age.clip(0,86400))
        if how=='median':d.loc[miss,'temp']=tmedian;extra=['missing_temp']
        elif how=='last':
            d['temp']=d.last_temp.fillna(tmedian);extra=['missing_temp','age_temp']
        elif how=='drop':d['temp']=tmedian
    else:d['temp']=d.temp.fillna(tmedian)
    d=features(d)
    return d,extra
def seq(d,ex):
    col=['ah','v','i60','i300','temp','v_slope','previous_cap','cutoff','variable','aging','v0']+ex
    gs=d.groupby(['source_part','cell','id'],sort=False)[col];first=gs.transform('first')
    return np.stack([gs.shift(j).fillna(first).to_numpy('float32') for j in [3,2,1,0]],axis=1)
def train_sequence(d,ex,train):
    xp=seq(d,ex);idx=np.flatnonzero(train)
    ref=float((d.t+d.target_s)[train & ~d.variable.astype(bool)].median());frac=(d.t/(d.t+d.target_s)).to_numpy('float32')
    def fit(ix):
        torch.manual_seed(407);mu=xp[ix].mean((0,1));scale=xp[ix].std((0,1)).clip(1e-6)
        enc=nn.LSTM(xp.shape[-1],16,batch_first=True);head=nn.Linear(16,1);opt=torch.optim.Adam([*enc.parameters(),*head.parameters()],lr=.005)
        rng=np.random.default_rng(407)
        def forward(x):return head(enc(torch.from_numpy((x-mu)/scale))[0][:,-1]).flatten().sigmoid()
        for e in range(12):
            for batch in np.array_split(rng.permutation(ix),max(1,len(ix)//192)):
                loss=(forward(xp[batch])-torch.from_numpy(frac[batch])).square().mean();opt.zero_grad();loss.backward();opt.step()
        def infer(x):
            with torch.no_grad(): return np.concatenate([forward(y).numpy() for y in np.array_split(x,max(1,(len(x)+799)//800))])*ref
        infer.weights=dict(mu=mu,scale=scale,reference_seconds=ref,encoder=enc.state_dict(),head=head.state_dict())
        return infer
    arr=np.empty(len(d))
    for aa,bb in LeaveOneGroupOut().split(idx,groups=d.cell.iloc[idx]):
        arr[idx[bb]]=fit(idx[aa])(xp[idx[bb]])
    full=fit(idx);arr[~train]=full(xp[~train])
    return arr,full
def build(raw,who,how):
    train=(raw.source_part.eq('fit')&raw.event).to_numpy()
    med=raw.loc[train&raw.temp.between(-40,100),'temp'].median()
    d,ex=adjusted(raw,how,med)
    prev=d.groupby(['source_part','cell','id'])[['ah','t']].diff();rate=(prev.ah*3600/prev.t).replace([np.inf,-np.inf],np.nan)
    mom=[]
    for var in [0,1]:
        z=rate[train&(d.variable==var)&(rate>.05)&(rate<8)];mom.append([z.mean(),z.std()])
    x=d[FEATURE+ex].to_numpy();xp=np.column_stack([x,d.ProgPy_circuit,gamma_inputs(d,mom)])
    y=d.target_s.to_numpy();pht,seqmodel=train_sequence(d,ex,train)
    def mdl(x,y,q=.5):return fit_model(x[train],y[train],'quantile',q)
    models=dict(clock=mdl(x,y),direct=mdl(xp,y),residual=mdl(xp,y-d.ProgPy_circuit.to_numpy()),progress=mdl(np.column_stack([x,pht]),y),lo=mdl(x,y,.05),hi=mdl(x,y,.95))
    def predict(dd,sequence):
        x=dd[FEATURE+ex].to_numpy();xp=np.column_stack([x,dd.ProgPy_circuit,gamma_inputs(dd,mom)]);clip=lambda z:np.clip(z,0,20000)
        o={name:clip(models[name].predict(x)) for name in ['clock','lo','hi']};o['direct']=clip(models['direct'].predict(xp));o['residual']=clip(dd.ProgPy_circuit.to_numpy()+models['residual'].predict(xp))
        o['progress']=clip(models['progress'].predict(np.column_stack([x,sequence])));o['route']=np.where(dd.variable,o['progress'],o['residual']);return pd.DataFrame(o)
    def future(one):
        dd,_=adjusted(one,how,med);return predict(dd,seqmodel(seq(dd,ex)))
    future.weights=dict(temperatures=how,temp_median=med,extra=ex,gamma=mom,trees=models,lstm=seqmodel.weights)
    return predict(d,pht),future
def equalw(x):
    return 1/x.groupby('cell').cell.transform('size').to_numpy()
def quant(y,w,p):
    order=np.argsort(y);ys=np.asarray(y)[order];ws=np.asarray(w)[order];return ys[min(len(ys)-1,np.searchsorted(np.cumsum(ws),p*ws.sum()))]
def regimes(x):
    return (x.variable.astype(int)*2+(x.i300>=2.5).astype(int)).to_numpy()
def gate_scores(x,ref='route',direct='direct'):
    weight=np.array([0,.25,.5,.75,1.]);sub=x[x.cell.isin(ROUTE)&x.event];ws={}
    for level in range(4):
        g=sub[regimes(sub)==level]
        if not len(g):ws[level]=0.;continue
        w=equalw(g);v=np.array([np.average(abs((1-k)*g[ref]+k*g[direct]-g.target_s),weights=w) for k in weight])
        ws[level]=float(weight[np.argmin(v)])
    return ws
def apply_gate(x,ws):
    w=np.array([ws[k] for k in regimes(x)]);return (1-w)*x.route+w*x.direct
def intervals(x):
    cal=x[x.cell.isin(CAL)];obs=cal[cal.event];L=np.minimum(x.lo,x.hi).to_numpy();U=np.maximum(x.lo,x.hi).to_numpy()
    def shifts(s,w,censor):
        t=s if censor else s[s.event]
        low=np.minimum(t.lo,t.hi)-t.target_s
        t2=s[s.event];up=t2.target_s-np.maximum(t2.lo,t2.hi)
        w1=equalw(t) if w else np.ones(len(t));w2=equalw(t2) if w else np.ones(len(t2))
        return np.array([quant(low,w1,.95),quant(up,w2,.95)])
    out={'uncal':(L,U)}
    for nm,balanced,local,censor in [('global',False,False,False),('cell',True,False,False),('load',True,True,False),('load_censor',True,True,True)]:
        common=shifts(cal,balanced,censor);ss=np.tile(common,(len(x),1))
        if local:
            for g in range(4):
                c=cal[regimes(cal)==g]
                if c.event.sum()<15:continue
                k=c.cell.nunique();factor=k/(k+2);q=shifts(c,balanced,censor)
                ss[regimes(x)==g]=(1-factor)*common+factor*q
        l=(L-ss[:,0]).clip(0,20000);u=(U+ss[:,1]).clip(0,20000);out[nm]=(np.minimum(l,u),np.maximum(l,u))
    return out
SETUPS={'historic':(CORE,'raw'),'core_raw':(CORE,'raw'),'aug_raw':(CORE+EXTRA,'raw'),'aug_median':(CORE+EXTRA,'median'),'aug_drop':(CORE+EXTRA,'drop'),'aug_last':(CORE+EXTRA,'last')}
FITS=ROOT/'work/fits'
META=['id','cell','landmark','t','protocol','ambient','variable','i300','event','target_s','fresh']
def read_inputs():
    files=[p for p in B.glob('*.pkl') if not p.stem.endswith(('_signals','_inventory'))]
    d=pd.concat([pd.read_pickle(p) for p in files],ignore_index=True).sort_values(['cell','id','landmark']).reset_index(drop=True)
    assert d.fresh.any() and set(CORE+EXTRA+ROUTE+CAL+SELECT)<=set(d.cell)
    d['source_part']='evaluation'
    return d
def historic_train():
    old=pd.read_csv(UP/'es2_input/v1/results/real_predictions.csv.gz')
    old=old[old.cell.isin(CORE)].sort_values(['cell','id','landmark']).copy();v=old.temp.between(-40,100)
    return old.assign(valid_temp=v,last_temp=old.temp.where(v),temp_age=np.where(v,0,86400),source_part='fit')
def estimate(arm):
    import joblib
    FITS.mkdir(exist_ok=True,parents=True);d=read_inputs();who,mode=SETUPS[arm]
    fit=historic_train() if arm=='historic' else d[d.cell.isin(who)].assign(source_part='fit')
    combined=pd.concat([fit,d],ignore_index=True);values,handle=build(combined,who,mode)
    q=values.iloc[len(fit):].reset_index(drop=True);x=pd.concat([d[META],q],axis=1);ws=gate_scores(x)
    q['blend']=(q.route+q.direct)/2;q['gate']=apply_gate(x,ws)
    output=q[['clock','progress','residual','direct','route','blend','gate']].copy()
    for name,(l,u) in intervals(x).items():output['L_'+name]=l;output['U_'+name]=u
    if arm=='historic':
        l,u=json.loads((PRIOR/'study/results/battery/forecast_fit.json').read_text())['edge_calibration']['base']
        output['L_original']=(np.minimum(q.lo,q.hi)-l).clip(0,20000);output['U_original']=(np.maximum(q.lo,q.hi)+u).clip(0,20000)
    output.to_pickle(FITS/(arm+'.pkl'));weights=dict(**handle.weights,routing=ws);joblib.dump(weights,FITS/(arm+'.joblib'),compress=3)
    save(ws,'work/fits/'+arm+'.json')
    print(arm,'trained',len(fit),len(output),ws,flush=True)
def make_predictor(w):
    pack=w['lstm'];enc=nn.LSTM(len(pack['mu']),16,batch_first=True);head=nn.Linear(16,1)
    enc.load_state_dict(pack['encoder']);head.load_state_dict(pack['head'])
    def infer(one):
        dd,ex=adjusted(one,w['temperatures'],w['temp_median'])
        xx=seq(dd,ex);mu,sd=pack['mu'],pack['scale']
        with torch.no_grad():
            xp=np.concatenate([head(enc(torch.from_numpy((a-mu)/sd))[0][:,-1]).flatten().sigmoid().numpy() for a in np.array_split(xx,max(1,(len(xx)+799)//800))])*pack['reference_seconds']
        x=dd[FEATURE+ex].to_numpy();p=np.column_stack([x,dd.ProgPy_circuit,gamma_inputs(dd,w['gamma'])]);m=w['trees']
        o={k:np.clip(m[k].predict(x),0,20000) for k in ['clock','lo','hi']};o['direct']=m['direct'].predict(p).clip(0,20000);o['residual']=(dd.ProgPy_circuit.to_numpy()+m['residual'].predict(p)).clip(0,20000)
        o['progress']=m['progress'].predict(np.column_stack([x,xp])).clip(0,20000);o['route']=np.where(dd.variable,o['progress'],o['residual'])
        q=pd.DataFrame(o);q['gate']=apply_gate(pd.concat([dd[['variable','i300']].reset_index(drop=True),q],axis=1),w['routing']);return q
    return infer
def collect():
    import shutil
    d=read_inputs();pieces=[d[META]];locks={}
    for arm in SETUPS:
        pieces.append(pd.read_pickle(FITS/(arm+'.pkl')).add_prefix(arm+'__'));locks[arm]=json.loads((FITS/(arm+'.json')).read_text())
    persist(pd.concat(pieces,axis=1),'battery/predictions.csv.gz');save(locks,'results/battery/routing_weights.json')
    p=ROOT/'results/battery/fitted';p.mkdir(exist_ok=True);shutil.copyfile(FITS/'aug_last.joblib',p/'primary_estimators.joblib')
def sensors():
    import joblib
    infer=make_predictor(joblib.load(FITS/'aug_last.joblib'));data=read_inputs()
    base=pd.read_pickle(FITS/'aug_last.pkl').gate.to_numpy();records=[];check=[]
    for p in sorted(B.glob('*_signals.pkl')):
        sx=pd.read_pickle(p)
        if sx.empty:continue
        cell=p.stem.replace('_signals','');original=data[data.cell==cell];tr=FITS/('sensor_'+cell+'.csv')
        if tr.exists():
            records.append(pd.read_csv(tr));continue
        rows=[]
        for (condition,method),sub in sx.groupby(['condition','method']):
            d=original.drop(columns=['ah','v','i60','i300','v_slope','v0']).merge(sub,on=['id','cell','landmark'],validate='one_to_one').sort_values(['id','landmark']).reset_index(drop=True)
            q=infer(d)
            if condition=='clean' and method=='none':
                delta=max(abs(q.gate-base[data.cell==cell]));check.append(dict(cell=cell,max_abs=delta))
                assert delta<.001,(cell,delta)
            for model in ['clock','residual','gate']:
                e=abs(q[model]-d.target_s)
                for nm,k in [('all',d.event),('exposed',d.event&d.injected),('unexposed',d.event&~d.injected)]:
                    if k.any():rows.append(dict(cell=cell,fresh=bool(d.fresh.iloc[0]),condition=condition,method=method,model=model,panel=nm,n=int(k.sum()),flags=int(d.flag[k].sum()),mae=e[k].mean(),sse=(e[k]**2).sum()))
        frame=pd.DataFrame(rows);frame.to_csv(tr,index=False);records.append(frame)
    persist(pd.concat(records),'battery/sensor_cell.csv')
    if check:persist(pd.DataFrame(check),'battery/restored_model_check.csv')
if __name__=='__main__':
    if sys.argv[1] in SETUPS:estimate(sys.argv[1])
    elif sys.argv[1]=='collect':collect()
    elif sys.argv[1]=='sensors':sensors()
