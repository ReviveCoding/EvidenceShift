"""Diagnostic tables by battery, sensor type and matched source cohort."""
import gzip,json
import numpy as np,pandas as pd
from common_io import ROOT, persist, bootstrap,save
from battery_eval import PRIMARY,REF,RAWREF
cfg=json.loads((ROOT/'config/online_adaptation.json').read_text())
GROUP={f'B{cell:04}':j for j,grp in enumerate(cfg['source_cohorts']) for cell in grp}
def main():
    dp=ROOT/'results/battery';cdir=ROOT/'work/battery'
    ts=[];first=True
    with gzip.open(dp/'prepared_landmarks.csv.gz','wt') as export:
        for p in sorted(cdir.glob('*.pkl')):
            if p.stem.endswith(('_inventory','_signals')):continue
            df=pd.read_pickle(p)
            df.to_csv(export,index=False,header=first,float_format='%.12g');first=False
            bad=df[~df.valid_temp]
            ts.append(dict(cell=p.stem,landmarks=len(df),invalid=len(bad),hot_or_low=(~df.temp.between(-40,100)).sum(),prior_available=bad.last_temp.notna().sum(),fallback=bad.last_temp.isna().sum(),min_temp=df.temp.min(),max_temp=df.temp.max()))
    persist(pd.DataFrame(ts),'battery/temp_audit.csv')
    d=pd.read_csv(dp/'point_cell.csv').query("split=='fresh' and group=='all'")
    subset=d[d.model.isin([REF,RAWREF,PRIMARY,'aug_last__route','aug_last__direct'])]
    persist(subset.groupby(['ambient','protocol','model']).agg(cells=('cell','size'),n=('n','sum'),mae=('mae','mean'),bias=('bias','mean')).reset_index(),'battery/conditions.csv')
    w=d.pivot(index='cell',columns='model',values='mae')
    a=pd.read_csv(ROOT/'results/adaptation/cells.csv').query("scope=='all30' and maturity=='all'").pivot(index='cell',columns='arm',values='mae')
    comparisons={'gate_minus_historic':w[PRIMARY]-w[REF],'last_minus_raw':w[PRIMARY]-w[RAWREF],'rolling_minus_frozen':a.own_rolling-a.frozen}
    group_rows=[]
    for label,diff in comparisons.items():
        cellgroups=pd.Series(diff.index.map(GROUP),index=diff.index);groups=sorted(cellgroups.unique());rng=np.random.default_rng(99811)
        # Resample experiment cohorts, keeping all cells in a drawn cohort.
        counts=np.array([(cellgroups==g).sum() for g in groups]);sums=np.array([diff[cellgroups==g].sum() for g in groups])
        ii=rng.integers(len(groups),size=(5000,len(groups)));v=sums[ii].sum(1)/counts[ii].sum(1)
        group_rows.append(dict(comparison=label,n_cells=len(diff),n_cohorts=len(groups),delta=diff.mean(),lo=np.quantile(v,.025),hi=np.quantile(v,.975)))
    persist(pd.DataFrame(group_rows),'battery/cohort_sensitivity.csv')
    sensor=pd.read_csv(dp/'sensor_cell.csv');sp=[]
    for (isfresh,panel,condition,model),grp in sensor.groupby(['fresh','panel','condition','model']):
        w=grp.pivot(index='cell',columns='method',values='mae')
        for method in ['legacy','median','elapsed']:
            for ref in ['none','legacy']:
                se=w[method]-w[ref];ci=bootstrap(se)
                sp.append(dict(fresh=isfresh,panel=panel,condition=condition,model=model,method=method,ref=ref,cells=len(w),delta=se.mean(),percent=100*se.mean()/w[ref].mean(),wins=(se<0).sum(),lo=ci[0],hi=ci[3]))
    persist(pd.DataFrame(sp),'battery/sensor_pairs.csv')
    thermal=pd.read_csv(ROOT/'results/thermal/cell.csv')
    persist(thermal.groupby(['cohort','protocol','model','arm','measure']).agg(cells=('cell','nunique'),value=('value','mean'),n=('n','sum')).reset_index(),'thermal/summary.csv')
    raw=pd.read_csv(ROOT/'results/documents/scoring.csv')
    persist(raw.groupby('arm').agg(exact=('exact','sum'),n=('exact','size'),false_assertion=('false_assertion','sum'),value=('value','sum'),unit=('unit','sum'),source=('source','sum')).reset_index(),'documents/arm_totals.csv')
    manifest=pd.read_csv(dp/'inventory.csv.gz');x=manifest[manifest.cell.isin(GROUP)].copy()
    x['before_landmark']=x.landmarks==0
    persist(x.groupby(['ambient','protocol','before_landmark','event']).agg(histories=('id','size')).reset_index(),'battery/inventory_conditions.csv')
    ds=pd.read_csv(ROOT/'results/battery/predictions.csv.gz',usecols=['cell','id','landmark','event','target_s','fresh'])
    new=ds[ds.fresh]
    assert new.id.nunique()==(x.landmarks>0).sum()
    assert x.id.is_unique and not new.duplicated(['cell','id','landmark']).any()
    assert new.cell.nunique()==len(GROUP) and all(new.target_s>=0)
    save({'fresh_mat_files':len(GROUP),'inventoried':len(x),'with_first_landmark':int((x.landmarks>0).sum()),'no_landmark_observed':int((x.before_landmark&x.event).sum()),'no_landmark_censored':int((x.before_landmark&~x.event).sum()),'all_cell_landmarks':len(ds),'max_restore_error_seconds':pd.read_csv(dp/'restored_model_check.csv').max_abs.max()},'results/battery/quality_checks.json')
if __name__=='__main__':main()
