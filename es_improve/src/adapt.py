"""Prospective, episode-blocked correction using only completed prior discharges."""
from common_io import *
from battery_eval import PRIMARY,service
from collections import defaultdict
CFG=json.loads((ROOT/'config/online_adaptation.json').read_text())
ARMS=['frozen','own_first4','own_rolling','sibling_only','sibling_plus_past']
def correct(pool,row):
    if not pool:return row.point,row.lo,row.hi,0
    a=np.asarray(pool,float);near=a[np.abs(a[:,0]-row.i300)<=1.]
    if len(near)>=8:a=near
    observed=a[a[:,2]==1,1];n=len(observed)
    if n<4:return row.point,row.lo,row.hi,n
    w=n/(n+8);pt=max(0,row.point+w*np.median(observed))
    if n<19:return pt,row.lo,row.hi,n
    # Use censoring lower bounds on the left; right-tail support requires observed outcomes.
    err=np.sort(a[:,1]);lower=err[max(0,int(np.floor(.05*(len(err)+1)))-1)]
    ordered=np.sort(observed);upper=ordered[min(n-1,int(np.ceil(.95*(n+1)))-1)]
    return pt,max(0,(1-w)*row.lo+w*(row.point+lower)),max(0,(1-w)*row.hi+w*(row.point+upper)),n
def previous(row):return (row.i300,row.target_s-row.point,int(row.event))
def main():
    x=pd.read_csv(ROOT/'results/battery/predictions.csv.gz');x=x[x.fresh].copy()
    x['point']=x[PRIMARY];x['lo']=x['aug_last__L_load_censor'];x['hi']=x['aug_last__U_load_censor']
    x=x.sort_values(['cell','id','landmark']);cols=['cell','id','landmark','i300','event','target_s','point','lo','hi'];x=x[cols]
    rows=[];pool={}
    for grp in CFG['source_cohorts']:
        donor=f'B{grp[0]:04d}';saved=defaultdict(list)
        for r in x[x.cell==donor].itertuples():saved[r.landmark].append(previous(r))
        for key,db in saved.items():
            if len(db)>48:saved[key]=[db[j] for j in np.linspace(0,len(db)-1,48).astype(int)]
        for idx in grp:
            cell=f'B{idx:04d}';own=defaultdict(list);nprev=0
            for ident,g in x[x.cell==cell].groupby('id',sort=True):
                for row in g.itertuples():
                    hist=own[row.landmark];other=saved[row.landmark] if cell!=donor else []
                    arms={'frozen':[],'own_first4':hist[:4],'own_rolling':hist[-64:]}
                    if cell!=donor:arms.update(sibling_only=other,sibling_plus_past=other+hist[-64:])
                    for a,db in arms.items():
                        pt,l,u,n=correct(db,row);l,u=min(l,u),max(l,u)
                        rows.append(dict(cell=cell,id=ident,landmark=row.landmark,event=row.event,target_s=row.target_s,arm=a,point=pt,lower=l,upper=u,n_prior=n,prior_episodes=nprev,donor=cell==donor))
                for row in g.itertuples():own[row.landmark].append(previous(row))
                nprev+=1
    d=pd.DataFrame(rows);persist(d,'adaptation/landmarks.csv.gz');metrics=[];paired=[]
    for scope,frame in [('all30',d),('target22',d[~d.donor])]:
        for arm,sub in frame.groupby('arm'):
            if scope=='all30' and arm.startswith('sibling'):continue
            baseline=frame[frame.arm=='frozen'].set_index(['cell','id','landmark'])
            for maturity,ss in [('all',sub),('first4',sub[sub.prior_episodes<4]),('after19',sub[sub.prior_episodes>=19])]:
                base=baseline.loc[pd.MultiIndex.from_frame(ss[['cell','id','landmark']])].reset_index()
                w=service(ss,ss.point>=900,base.point.to_numpy()>=900,900)
                for c,me in ss.groupby('cell'):
                    obs=me[me.event];y=obs.target_s;l=obs.lower;u=obs.upper
                    if obs.empty:continue
                    inside=me.target_s.between(me.lower,me.upper)&me.event
                    metrics.append(dict(scope=scope,arm=arm,maturity=maturity,cell=c,n=len(obs),mae=abs(obs.point-y).mean(),coverage=y.between(l,u).mean(),width=(u-l).mean(),score=((u-l)+20*(l-y).clip(lower=0)+20*(y-u).clip(lower=0)).mean(),coverage_low=inside.mean(),coverage_high=(inside|(~me.event&(me.target_s<=me.upper))).mean(),**w.loc[c][['EOD_lo','EOD_hi','complete_lo','complete_hi']].to_dict()))
    m=pd.DataFrame(metrics);persist(m,'adaptation/cells.csv');persist(m.groupby(['scope','arm','maturity']).mean(numeric_only=True).reset_index(),'adaptation/summary.csv')
    for scope,g in m[m.maturity=='all'].groupby('scope'):
        for metric in ['mae','coverage','width','score','EOD_lo','EOD_hi','complete_lo','complete_hi']:
            tab=g.pivot(index='cell',columns='arm',values=metric)
            for arm in tab:
                de=tab[arm]-tab.frozen;ci=bootstrap(de);paired.append(dict(scope=scope,metric=metric,arm=arm,n=len(de),delta=de.mean(),lo=ci[0],hi=ci[3]))
    persist(pd.DataFrame(paired),'adaptation/paired.csv')
if __name__=='__main__':main()
