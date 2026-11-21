from common_io import *
import subprocess
import joblib
def extract():
    import battery_data as bd
    bd.OUT=ROOT/'work/hot';bd.OUT.mkdir(exist_ok=True,parents=True)
    for j in range(21,29):
        cell='RW'+str(j);path=bd.OUT/(cell+'.pkl')
        if path.exists():continue
        for name,ambient,it in bd.trajectories(cell):
            rec=bd.parse_cell(name,ambient,it);pd.DataFrame(rec).to_pickle(bd.OUT/(cell+'_inventory.pkl'))
            print(cell,len(rec),flush=True)
def assess():
    from battery_model import B,CORE,EXTRA,ROUTE,CAL,SELECT,FITS,make_predictor,intervals
    old=pd.read_csv(UP/'es2_input/v1/results/real_predictions.csv.gz');old=old[old.cell.isin(CORE)].sort_values(['cell','id','landmark']).copy()
    old['valid_temp']=old.temp.between(-40,100);old['last_temp']=old.temp.where(old.valid_temp);old['temp_age']=np.where(old.valid_temp,0,86400);old['source_part']='fit'
    d=pd.concat([pd.read_pickle(B/(c+'.pkl')) for c in sorted(set(CORE+EXTRA+CAL+ROUTE+SELECT))],ignore_index=True)
    h=pd.concat([pd.read_pickle(ROOT/'work/hot'/('RW'+str(i)+'.pkl')) for i in range(21,29)],ignore_index=True)
    d=pd.concat([d,h],ignore_index=True).sort_values(['cell','id','landmark']).reset_index(drop=True);d['source_part']='evaluation'
    lock=json.loads((ROOT/'results/battery/routing_weights.json').read_text());metrics=[];records=[]
    for name,mode in [('historic','raw'),('aug_raw','raw'),('aug_last','last')]:
        weights=joblib.load(FITS/(name+'.joblib'));q=make_predictor(weights)(d);x=pd.concat([d,q],axis=1)
        values=intervals(x)
        if name=='historic':
            a,b=json.loads((PRIOR/'study/results/battery/forecast_fit.json').read_text())['edge_calibration']['base']
            l=np.minimum(q.lo,q.hi);u=np.maximum(q.lo,q.hi);values['original']=((l-a).clip(0,20000),(u+b).clip(0,20000))
        for g,(l,u) in values.items():x['L_'+g]=l;x['U_'+g]=u
        x=x[x.cell.isin(h.cell.unique())].copy();x['cohort']=np.where(x.cell.isin(['RW25','RW26','RW27','RW28']),'high','low')
        records.append(x[['cell','id','landmark','event','target_s','protocol','cohort','clock','direct','route','gate',*[v for v in x if v.startswith(('L_','U_'))]]].assign(model=name))
        for (c,p),w in x[x.event].groupby(['cell','protocol']):
            for a in ['route','gate','direct','clock']:
                metrics.append(dict(model=name,arm=a,cell=c,protocol=p,cohort=w.cohort.iloc[0],n=len(w),measure='mae',value=np.mean(abs(w[a]-w.target_s))))
            for g in values:
                l=w['L_'+g];u=w['U_'+g];y=w.target_s
                for m,v in [('coverage',y.between(l,u).mean()),('below',(y<l).mean()),('above',(y>u).mean()),('width',(u-l).mean())]:
                    metrics.append(dict(model=name,arm=g,cell=c,protocol=p,cohort=w.cohort.iloc[0],n=len(w),measure=m,value=v))
    persist(pd.concat(records),'thermal/rows.csv.gz');persist(pd.DataFrame(metrics),'thermal/cell.csv')
    save({p.name:digest(p) for p in [RAW/'randomwalk_set4.zip',RAW/'randomwalk_set6.zip']},'results/thermal/hashes.json')
if __name__=='__main__':{'extract':extract,'assess':assess}[sys.argv[1]]()
