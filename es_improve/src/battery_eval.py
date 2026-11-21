"""Cell-level metrics, prospective service policy choice and censor-aware paired bounds."""
from common_io import *
CFG=json.loads((ROOT/'config/protocol.json').read_text())['battery']
REF='historic__route';RAWREF='aug_raw__gate';PRIMARY='aug_last__gate'
def service(z,a,b,h):
    diff=np.asarray(a,int)-np.asarray(b,int);known_f=z.event.to_numpy()&(z.target_s.to_numpy()<h);known_ok=z.target_s.to_numpy()>=h;unknown=~(known_f|known_ok)
    frame=pd.DataFrame({'cell':z.cell.to_numpy(),'n':1,'accept':np.asarray(a,int),'base_accept':np.asarray(b,int)})
    for key,k in [('EOD',known_f),('complete',known_ok)]:
        frame[key+'_lo']=diff*k+np.minimum(diff,0)*unknown
        frame[key+'_hi']=diff*k+np.maximum(diff,0)*unknown
        frame[key+'_abs_lo']=np.asarray(a)*k;frame[key+'_abs_hi']=np.asarray(a)*(k|unknown)
    return frame.groupby('cell').mean(numeric_only=True)
def service_pred(d,arm,h):
    col,w,offset=arm
    return (1-w)*d[col]+w*d['aug_last__L_load_censor']>=h+offset
def select_service(d):
    h=900;g=d[d.cell.isin(CFG['service_select'])];base=g[REF]>=h
    opts=[(REF,0,0)]
    for key in [PRIMARY,RAWREF,'aug_last__direct','aug_last__route']:
        for w in [0,.25,.5,1.]:
            for off in [-450,-300,-150,0,150,300,450,600]:opts.append((key,w,off))
    rows=[]
    for i,opt in enumerate(opts):
        a=service(g,service_pred(g,opt,h),base,h).mean()
        rows.append(dict(index=i,arm=opt[0],weight=opt[1],offset=opt[2],**a.to_dict()))
    df=pd.DataFrame(rows);persist(df,'battery/service_selection.csv')
    ec=df[df.EOD_hi<=1e-12].sort_values(['complete_lo','EOD_hi','index'],ascending=[False,True,True]).iloc[0]
    ce=df[df.complete_lo>=-1e-12].sort_values(['EOD_hi','complete_lo','index'],ascending=[True,False,True]).iloc[0]
    lock=dict(same_risk=opts[int(ec['index'])],same_completion=opts[int(ce['index'])]);save(lock,'results/battery/service_lock.json')
    return lock
def main():
    d=pd.read_csv(ROOT/'results/battery/predictions.csv.gz')
    lock=select_service(d);fresh=d[d.fresh].copy();nong=d[d.cell.isin(CFG['service_select'])].copy()
    point=[k for k in d if '__' in k and '__L_' not in k and '__U_' not in k];low=[k for k in d if '__L_' in k]
    cells=[];ints=[];services=[];diff=[]
    tests={'fresh':fresh,'service_selection_cells':nong}
    for split,z in tests.items():
        for cell,h in z.groupby('cell'):
            for group,m in [('all',np.ones(len(h),bool)),('high_current',h.i300>=2.5),('lower_current',h.i300<2.5)]:
                g=h[m];ev=g[g.event]
                if ev.empty:continue
                for arm in point:
                    er=ev[arm]-ev.target_s
                    cells.append(dict(split=split,cell=cell,ambient=ev.ambient.iloc[0],protocol=ev.protocol.iloc[0],group=group,model=arm,n=len(ev),mae=er.abs().mean(),bias=er.mean(),rmse=np.sqrt((er**2).mean())))
                for lo in low:
                    hi=lo.replace('__L_','__U_');l=ev[lo];u=ev[hi];v=ev.target_s
                    miss_low=v<l;miss_high=v>u;inside=g.target_s.between(g[lo],g[hi])&g.event;possible=inside|(~g.event&(g.target_s<=g[hi]))
                    ints.append(dict(split=split,cell=cell,ambient=ev.ambient.iloc[0],protocol=ev.protocol.iloc[0],group=group,model=lo.replace('__L_','__'),n=len(ev),coverage=(~(miss_low|miss_high)).mean(),below=miss_low.mean(),above=miss_high.mean(),width=(u-l).mean(),interval_score=(u-l+20*(l-v).clip(lower=0)+20*(v-u).clip(lower=0)).mean(),coverage_lower=inside.mean(),coverage_upper=possible.mean()))
        for h in [300,600,900,1200,1800]:
            for mode,rule in dict(old=(REF,0,0),primary=(PRIMARY,0,0),same_data=(RAWREF,0,0),lower=('aug_last__gate',1,0),**lock).items():
                g=service(z,service_pred(z,rule,h),z[REF]>=h,h).reset_index()
                g['mode']=mode;g['horizon']=h;g['split']=split;services.append(g)
    cs=pd.DataFrame(cells);iv=pd.DataFrame(ints);ss=pd.concat(services)
    persist(cs,'battery/point_cell.csv');persist(iv,'battery/interval_cell.csv');persist(ss,'battery/service_cell.csv')
    persist(cs.groupby(['split','group','model']).agg(cells=('cell','nunique'),mae=('mae','mean'),rmse=('rmse','mean'),bias=('bias','mean')).reset_index(),'battery/point_summary.csv')
    persist(iv.groupby(['split','group','model']).agg(cells=('cell','nunique'),coverage=('coverage','mean'),below=('below','mean'),above=('above','mean'),width=('width','mean'),score=('interval_score','mean'),coverage_lower=('coverage_lower','mean'),coverage_upper=('coverage_upper','mean')).reset_index(),'battery/interval_summary.csv')
    persist(ss.groupby(['split','horizon','mode']).mean(numeric_only=True).reset_index(),'battery/service_summary.csv')
    freshcs=cs[(cs.split=='fresh')&(cs.group=='all')]
    w=freshcs.pivot(index='cell',columns='model',values='mae')
    for arm in point:
        for ref in [REF,RAWREF,'aug_last__route','aug_last__direct']:
            a=w[arm]-w[ref];ci=bootstrap(a);diff.append(dict(arm=arm,ref=ref,delta=a.mean(),percent=100*a.mean()/w[ref].mean(),wins=(a<0).sum(),ties=(a==0).sum(),n=len(a),lo=ci[0],hi=ci[3]))
    persist(pd.DataFrame(diff),'battery/point_pairs.csv')
    findings=[]
    for m,g in ss.query('split=="fresh" and horizon==900').groupby('mode'):
        for met in ['EOD','complete']:
            l=g[met+'_lo'];u=g[met+'_hi'];findings.append(dict(mode=m,metric=met,lower=l.mean(),upper=u.mean(),sample_low=bootstrap(l)[0],sample_high=bootstrap(u)[3]))
    persist(pd.DataFrame(findings),'battery/service_uncertainty.csv')
    se=pd.read_csv(ROOT/'results/battery/sensor_cell.csv')
    persist(se.groupby(['fresh','condition','method','model','panel']).agg(cells=('cell','nunique'),mae=('mae','mean'),n=('n','sum'),flags=('flags','sum')).reset_index(),'battery/sensor_summary.csv')
    inv=pd.read_csv(ROOT/'results/battery/inventory.csv.gz')
    fresh_ids={f'B{j:04d}' for j in range(25,57) if j not in (35,37)}
    baseline=inv[inv.cell.isin(fresh_ids)]
    save(dict(fresh_cells=sorted(fresh.cell.unique()),inventory_cells=sorted(baseline.cell.unique()),inventoried_histories=len(baseline),landmark_histories=fresh.id.nunique(),histories_no_landmark=(baseline.landmarks==0).sum(),landmarks=len(fresh),observed=int(fresh.event.sum()),censored=int((~fresh.event).sum()),fresh_splits_disjoint=set(fresh.cell).intersection(CFG['fit_core']+CFG['fit_extra']+CFG['routing_dev']+CFG['interval_dev']+CFG['service_select'])==set()),'results/battery/denominators.json')
if __name__=='__main__':main()
