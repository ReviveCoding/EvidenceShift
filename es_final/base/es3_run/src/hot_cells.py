"""Protocol routing frozen on original development cells, tested on separate 40 C discharge cohorts."""
import gc,io,zipfile,json,time
import numpy as np,pandas as pd
from scipy.io import loadmat
from study import RAW,HOME,OUT,WORK,V1,write,sha
from forecast import progress,matrix,FEATURE,fit_model
from external_data import process,features
F=OUT/'followup';F.mkdir(exist_ok=True)
def main():
    assert sha(HOME/'config/followup.json')==json.loads((HOME/'config/followup_lock.json').read_text())['sha256']
    rows=[];inventory=[];source=[]
    for group,cells in [(4,['RW25','RW26','RW27','RW28']),(6,['RW21','RW22','RW23','RW24'])]:
        p=RAW/f'randomwalk_set{group}.zip';source.append(dict(group=group,sha256=sha(p),bytes=p.stat().st_size))
        with zipfile.ZipFile(p) as z:
            for cell in cells:
                name=next(n for n in z.namelist() if n.endswith('/'+cell+'.mat'))
                steps=loadmat(io.BytesIO(z.read(name)),simplify_cells=True)['data']['step']
                # Same unidirectional extraction as the original EXT3 panel, endpoints specific to these archives.
                one,inv=process(cell,steps,3)
                for r in one:r['split']='HOT'+str(group)
                rows.extend(one);inventory.extend(inv);del steps,one;gc.collect()
    fresh=features(pd.DataFrame(rows));fresh.to_csv(F/'hot_source_landmarks.csv.gz',index=False,float_format='%.10g')
    pd.DataFrame(inventory,columns=['id','cell','protocol','event','duration_s','net_Ah','charge_samples']).to_csv(F/'hot_inventory.csv.gz',index=False)
    old=pd.read_csv(V1/'results/real_predictions.csv.gz')
    d=features(pd.concat([old,fresh],ignore_index=True).sort_values(['cell','id','landmark']).reset_index(drop=True));train=((d.split=='TRAIN')&d.event).to_numpy()
    y=d.target_s.to_numpy();x=d[FEATURE].to_numpy();phy=d.ProgPy_circuit.to_numpy()
    phy_time,ref=progress(d,train);mom=json.loads((OUT/'forecast_fit.json').read_text())['gamma_moments'];xx=matrix(d,mom)
    pred={}
    for name,featureset,offset in [('clock',x,0),('PHT',np.column_stack([x,phy_time]),0),('physics_features_direct',xx,0),('physics_residual',xx,phy)]:
        m=fit_model(featureset[train],(y-offset)[train],'quantile',.5)
        pred[name]=np.clip(m.predict(featureset)+offset,0,20000)
    route={};diagnostics=[]
    for flag in [0,1]:
        ids=(d.split=='DEV')&d.event&(d.variable==flag)
        for arm,p in pred.items():
            for cell in d.cell[ids].unique():
                k=(ids&(d.cell==cell)).to_numpy()
                diagnostics.append(dict(variable=flag,arm=arm,cell=cell,n=int(k.sum()),mae=float(np.abs(p[k]-y[k]).mean())))
        tab=pd.DataFrame(diagnostics);route[flag]=tab[tab.variable==flag].groupby('arm').mae.mean().idxmin()
    write(F/'hot_route_lock.json',dict(time=time.time(),route=route,original_dev_cells=['B0007','RW5'],DEV=diagnostics,archive_identity=source))
    pred['routed']=np.where(d.variable,pred[route[1]],pred[route[0]])
    mask=d.split.isin(['HOT4','HOT6']);save=d.loc[mask,['id','cell','split','protocol','event','landmark','target_s']].copy()
    for arm,p in pred.items():save[arm]=p[mask]
    save.to_csv(F/'hot_predictions.csv.gz',index=False,float_format='%.10g')
    metrics=[]
    for (split,cell),g in save.groupby(['split','cell']):
        for protocol,gg in [('all',g),*g.groupby('protocol')]:
            done=gg[gg.event]
            if not len(done):continue
            for arm in pred:
                err=done[arm]-done.target_s
                metrics.append(dict(split=split,cell=cell,protocol=protocol,arm=arm,observed=len(done),eligible=len(gg),cycles=gg.id.nunique(),mae=err.abs().mean(),rmse=np.sqrt((err**2).mean()),bias=err.mean()))
    pd.DataFrame(metrics).to_csv(F/'hot_forecast_metrics.csv',index=False)
    print('complete',len(save),route,flush=True)
if __name__=='__main__':main()
