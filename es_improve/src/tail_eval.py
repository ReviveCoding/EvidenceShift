"""Compare widths, tail accuracy and service after finite-sample residual ranks."""
from collections import defaultdict
import numpy as np, pandas as pd
from common_io import ROOT, persist
from battery_eval import service, PRIMARY
import json
CFG=json.loads((ROOT/'config/online_adaptation.json').read_text())
CAL=json.loads((ROOT/'config/protocol.json').read_text())['battery']['interval_dev']

def tail(a,alpha):
    n=len(a); ev=a[a[:,2]==1,1]
    if not len(ev): return None
    lo=np.sort(a[:,1])[max(0,int(np.floor((n+1)*alpha))-1)]
    hi=np.sort(ev)[min(len(ev)-1,int(np.ceil((len(ev)+1)*(1-alpha)))-1)]
    return lo,hi

def optional(a,current):
    if not len(a): return None
    d=np.array(a); nearby=d[np.abs(d[:,0]-current)<=1]
    if nearby[:,2].sum()>=19:d=nearby
    return d if d[:,2].sum()>=19 else None

def source(a,current,var):
    fam=a[a[:,4]==var]; near=fam[np.abs(fam[:,0]-current)<=1]
    for d in [near,fam,a]:
        obs=d[d[:,2]==1]
        if len(obs)>=19 and len(np.unique(obs[:,3]))>=2:return d
    return a

def as_tuple(r):return (r.i300,r.target_s-r.point,int(r.event))
def main():
    fields=['cell','id','landmark','event','target_s','variable','protocol','i300',PRIMARY,'aug_last__L_load_censor','aug_last__U_load_censor']
    x=pd.read_csv(ROOT/'results/battery/predictions.csv.gz',usecols=fields).rename(columns={PRIMARY:'point','aug_last__L_load_censor':'lo','aug_last__U_load_censor':'hi'})
    gd=pd.read_csv(ROOT/'results/tails/group3_predictions.csv.gz')
    siblings={f'B{c:04d}':f'B{grp[0]:04d}' for grp in CFG['source_cohorts'] for c in grp[1:]}
    donors=sorted(set(siblings.values())|set(CAL)); pool=defaultdict(list); sib={}
    for j,donor in enumerate(donors):
        for lm,g in x[x.cell==donor].sort_values('id').groupby('landmark'):
            num=min(48,len(g)); g=g.iloc[np.linspace(0,len(g)-1,num).astype(int)]
            history=[as_tuple(row) for row in g.itertuples()]
            sib[donor,lm]=history
            pool[lm].extend([(*as_tuple(row),j,row.variable) for row in g.itertuples()])
    pool={lm:np.array(aa) for lm,aa in pool.items()};rows=[]
    hot=pd.read_csv(ROOT/'results/tails/hot_predictions.csv.gz');low=hot.cell.isin(['RW21','RW22','RW23','RW24'])
    for split,d in [('aging22',x[x.cell.isin(siblings)]),('group3',gd),('hot_low4',hot[low]),('hot_high4',hot[~low])]:
        for cell,dev in d.groupby('cell'):
            history=defaultdict(list)
            for _,episode in dev.sort_values(['id','landmark']).groupby('id',sort=True):
                for r in episode.itertuples():
                    a=source(pool[r.landmark],r.i300,r.variable)
                    own=optional(history[r.landmark][-64:],r.i300)
                    related=optional(sib.get((siblings.get(cell),r.landmark),[]),r.i300)
                    center=r.point
                    ss=tail(a,.05)
                    def as_band(pair):return max(0,center+pair[0]),max(0,center+pair[1])
                    arms={'frozen':(r.lo,r.hi),'rank90':as_band(ss)}
                    for name,alpha in [('envelope90',.05),('envelope95',.025)]:
                        bands=[(r.lo,r.hi)]
                        for bank in (a,related,own):
                            if bank is not None:bands.append(as_band(tail(bank,alpha)))
                        arms[name]=min(l for l,u in bands),max(u for l,u in bands)
                    for arm,(l,u) in arms.items():
                        rows.append(dict(split=split,cell=cell,id=r.id,landmark=r.landmark,protocol=r.protocol,
                                         event=r.event,target_s=r.target_s,arm=arm,lo=l,hi=u,base_lo=r.lo))
                for r in episode.itertuples():history[r.landmark].append(as_tuple(r))
    out=pd.DataFrame(rows);assert (out.hi>=out.lo).all()
    persist(out,'tails/bands.csv.gz');metrics=[]
    for (split,arm),d in out.groupby(['split','arm']):
        for group in ['all',*sorted(d.protocol.unique())]:
            s=d if group=='all' else d[d.protocol==group]
            operational=service(s,s.lo>=900,s.base_lo>=900,900)
            for c,g in s.groupby('cell'):
                e=g[g.event]; y=e.target_s
                if not len(e):continue
                inside=g.event & g.target_s.between(g.lo,g.hi)
                metrics.append(dict(split=split,arm=arm,group=group,cell=c,n=len(g),observed=len(e),coverage=y.between(e.lo,e.hi).mean(),
                     below=(y<e.lo).mean(),above=(y>e.hi).mean(),width=(e.hi-e.lo).mean(),
                     score=((e.hi-e.lo)+20*(e.lo-y).clip(lower=0)+20*(y-e.hi).clip(lower=0)).mean(),
                     identification_lo=inside.mean(),identification_hi=(inside|(~g.event&(g.target_s<=g.hi))).mean(),
                     **operational.loc[c][['accept','EOD_lo','EOD_hi','complete_lo','complete_hi']].to_dict()))
    m=pd.DataFrame(metrics);persist(m,'tails/cells.csv')
    forsum=m.drop(columns='cell').groupby(['split','arm','group'])
    avg=forsum.mean().drop(columns=['observed','n']); avg['cells']=forsum.size();avg['observed']=forsum['observed'].sum(); avg['total']=forsum['n'].sum()
    persist(avg.reset_index(),'tails/summary.csv')

if __name__=='__main__':main()
