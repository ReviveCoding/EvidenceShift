"""Prospective start-of-discharge 15 minute service decision including early shutdowns."""
import sys, json, subprocess
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from common_io import ROOT,persist,save,bootstrap
from battery_eval import service
import battery_data as bd
CFG=json.loads((ROOT/'config/onset_followup.json').read_text())
GROUPS=json.loads((ROOT/'config/online_adaptation.json').read_text())['source_cohorts']
NEW=[f'B{i:04d}' for g in GROUPS for i in g]
DONOR=[f'B{g[0]:04d}' for g in GROUPS]
TRAIN=CFG['train']; CAL=CFG['threshold_source']; WORK=ROOT/'work/onset'
def extract(cell):
    WORK.mkdir(exist_ok=True,parents=True)
    inv=pd.read_pickle(ROOT/'work/battery'/(cell+'_inventory.pkl')).set_index('id')
    rows=[];cap=2.
    for _,ambient,traces in bd.trajectories(cell):
        for j,(protocol,t,ii,v,T) in enumerate(traces,1):
            ident=f'{cell}-{j:05d}'
            if ident not in inv.index:continue
            z=inv.loc[ident];t,ii,v,T=[np.atleast_1d(a).astype(float).ravel() for a in (t,ii,v,T)]
            finite=np.isfinite(t+ii+v);t,ii,v,T=[a[finite] for a in [t,ii,v,T]]
            good=np.r_[True,np.diff(t)>0];t,ii,v,T=[a[good] for a in [t,ii,v,T]]
            load=np.flatnonzero(ii>.15);a=load[0];last=load[-1]+1
            temp=T[a] if -40<=T[a]<=100 else np.nan
            rows.append(dict(cell=cell,id=ident,ambient=ambient,protocol=protocol,event=z.event,target_s=z.duration,early=z.landmarks==0,
                 v=v[a],i=ii[a],temp=temp,missing=float(not np.isfinite(temp)),capacity=cap,aging=float(cell.startswith('B')),variable=float(protocol in ['pulse','random_walk'])))
            if z.event and protocol in ['constant','RW_reference']:
                tt=t[a:last]-t[a];amp=bd.energy(ii[a:last],tt);amount=np.interp(z.duration,tt,amp)
                if .3<amount<3:cap=amount
    d=pd.DataFrame(rows);assert len(d)==len(inv)
    d.to_csv(WORK/(cell+'.csv'),index=False)
def assess():
    names=list(dict.fromkeys(TRAIN+CAL+NEW))
    d=pd.concat([pd.read_csv(WORK/(c+'.csv')) for c in names],ignore_index=True).sort_values(['cell','id']).reset_index(drop=True)
    columns=['v','i','temp','missing','capacity','aging','variable']
    known=d.event|(d.target_s>=900); fail=d.event&(d.target_s<900); worst=d.target_s<900
    fit=d[d.cell.isin(TRAIN)&known]; weights=1/fit.groupby('cell').id.transform('size');weights*=len(weights)/weights.sum()
    model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=1,random_state=349,early_stopping=False)
    model.fit(fit[columns],fail.loc[fit.index],sample_weight=weights)
    d['trained']=model.predict_proba(d[columns])[:,1]
    for _,g in d.groupby('cell'):
        prev=[];ff=[]
        for r in g.itertuples():
            n=len(prev); avg=(sum(prev)+.5)/(n+1)
            ff.append((16*r.trained+n*avg)/(16+n));prev.append(float(worst.loc[r.Index]));prev=prev[-32:]
        d.loc[g.index,'feedback']=ff
    def rule(z,a,threshold=0):
        if a=='always':return np.ones(len(z),bool)
        if a=='voltage':return (z.v>3.2).to_numpy()
        if a=='capacity':return ((z.v>3.2)&(3600*z.capacity/z.i>=900)).to_numpy()
        return ((z.v>3.2)&(z[a]<=threshold)).to_numpy()
    def absolute(z,action):
        return service(z,action,np.zeros(len(z),bool),900)[['accept','EOD_abs_lo','EOD_abs_hi','complete_abs_lo','complete_abs_hi']]
    out=[];records=[];curves=[];thresholds=[]
    for scope,grp,evcells in [('new30_source',CAL,NEW),('siblings22_source',CAL,[c for c in NEW if c not in DONOR]),('siblings22_donor',DONOR,[c for c in NEW if c not in DONOR])]:
        dev=d[d.cell.isin(grp)];test=d[d.cell.isin(evcells)].copy()
        for arm in ['always','voltage','capacity','trained','feedback']:
            thresh=0
            if arm in ['trained','feedback']:
                candidates=[]
                for h in np.r_[-1.,np.linspace(0,1,51)]:
                    rec=absolute(dev,rule(dev,arm,h)).mean()
                    candidates.append((rec.EOD_abs_hi<=.05+1e-12,rec['accept'], -rec.EOD_abs_hi,-h,h))
                    curves.append(dict(scope=scope,arm=arm,h=h,**rec.to_dict()))
                thresh=max(candidates)[-1]
                thresholds.append(dict(scope=scope,arm=arm,threshold=thresh,develop_cells=grp))
            act=rule(test,arm,thresh);test['action']=act
            for g,z in [('all',test),('before_first_landmark',test[test.early]),('reached_first_landmark',test[~test.early])]:
                if z.empty: continue
                a=absolute(z,z.action).reset_index();a['scope']=scope;a['arm']=arm;a['group']=g;a['n']=a.cell.map(z.cell.value_counts());out.append(a)
            records.append(test[['cell','id','target_s','event','early','action']].assign(scope=scope,arm=arm))
    persist(d,'onset/at_start.csv.gz');persist(pd.concat(records),'onset/decisions.csv.gz')
    cc=pd.concat(out);persist(cc,'onset/cells.csv')
    agg=cc.groupby(['scope','arm','group']).agg(cells=('cell','size'),n=('n','sum'),accept=('accept','mean'),fail_lo=('EOD_abs_lo','mean'),fail_hi=('EOD_abs_hi','mean'),complete_lo=('complete_abs_lo','mean'),complete_hi=('complete_abs_hi','mean')).reset_index();persist(agg,'onset/summary.csv')
    save(thresholds,'results/onset/thresholds.json');persist(pd.DataFrame(curves),'onset/calibration.csv')
if __name__=='__main__':
    if len(sys.argv)>1:extract(sys.argv[1])
    else:
        for cell in dict.fromkeys(TRAIN+CAL+NEW):
            if not (WORK/(cell+'.csv')).exists():subprocess.run([sys.executable,__file__,cell],check=True)
        assess()
