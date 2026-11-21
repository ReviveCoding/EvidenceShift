import io,zipfile,gc,sys
from paths_es import *
from scipy.io import loadmat
from external_data import process,features
import forecast
dest=out('battery')
def main():
    rows=[];inv=[];sources=[]
    for group in (5,7):
        path=RAW/f'randomwalk_set{group}.zip'
        with zipfile.ZipFile(path) as z:
            mats=sorted(n for n in z.namelist() if n.endswith('.mat') and '/Matlab/' in n)
            assert len(mats)==4
            for name in mats:
                cell=Path(name).stem
                steps=loadmat(io.BytesIO(z.read(name)),simplify_cells=True)['data']['step']
                tags=pd.Series([str(s['comment']).lower().strip() for s in steps]).value_counts().to_dict()
                # Both archives are discharged by random loads at room temperature.
                assert 'discharge (random walk)' in tags, tags
                one,inventory=process(cell,steps,3)
                for r in one:r['split']='EXT3' if group==5 else 'EXT1'
                rows.extend(one);inv.extend(inventory)
                sources.append(dict(group=group,cell=cell,member=name,tags=tags,sha256=sha(path)))
                print(group,cell,len(one),len(inventory),flush=True);del steps;gc.collect()
    write(dest/'archives.json',sources)
    output(pd.DataFrame(inv,columns=['id','cell','protocol','event','duration_s','net_Ah','charge_samples']),dest/'inventory.csv.gz')
    data=features(pd.DataFrame(rows));output(data,dest/'source_landmarks.csv.gz')
    # upstream split captions EXT3/EXT1 reserved staging identifiers only
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        w=Path(tmp);data.to_pickle(w/'external.pkl')
        forecast.WORK=w;forecast.OUT=dest
        import torch
        torch.set_num_threads(1)
        forecast.main()
    del data
    for path in list(dest.glob('*.csv'))+[dest/'forecast_predictions.csv.gz']:
        d=pd.read_csv(path)
        if 'split' in d:d['split']=d.split.replace({'EXT3':'NASA5','EXT1':'NASA7'});output(d,path)
    d=pd.read_csv(dest/'forecast_predictions.csv.gz')
    d=d[d.split.isin(['NASA5','NASA7'])].copy()
    import json
    route=json.loads((BASE/'es3_run/results/followup/hot_route_lock.json').read_text())['route']
    rename={'clock':'clock_only','PHT':'clock_plus_PHT','physics_features_direct':'direct_same_features','physics_residual':'physics_residual'}
    d['protocol_routed']=np.where(d.protocol.eq('RW_reference'),d[rename[route['0']]],d[rename[route['1']]])
    output(d,dest/'new_predictions.csv.gz')
    sums=[];hs=[];interval=[];noise=[]
    for cell,g in d.groupby('cell'):
        for protocol,h in [('all',g),*g.groupby('protocol')]:
            s=h[h.event];rec=dict(cell=cell,protocol=protocol,n=len(h),observed=len(s),histories=h.id.nunique())
            for col in ['clock_only','clock_plus_PHT','PHT_replaces_clock','circuit','gamma_median','coulomb','direct_same_features','physics_residual','protocol_routed']:
                er=s[col]-s.target_s
                sums.append(dict(**rec,arm=col,mae=er.abs().mean(),rmse=np.sqrt((er**2).mean()),bias=er.mean()))
            for key in [i[2:] for i in d if i.startswith('L_')]:
                l,u=s['L_'+key],s['U_'+key];y=s.target_s
                interval.append(dict(**rec,arm=key,score=(u-l+20*(l-y).clip(lower=0)+20*(y-u).clip(lower=0)).mean(),coverage=((l<=y)&(y<=u)).mean(),width=(u-l).mean()))
            for key in [i for i in d if i.startswith('D_')]:
                noise.append(dict(**rec,arm=key,mae=(s[key]-s.target_s).abs().mean()))
            for h1,h2 in [(300,600),(600,720),(600,900),(900,1200),(1200,1800)]:
                # failure is T<h; equality T=h is success. An observed censor time C guarantees T>=C.
                sure=h.event&(h.target_s>=h1)&(h.target_s<h2)
                unknown=(~h.event)&(h.target_s<h2)
                hs.append(dict(**rec,h1=h1,h2=h2,definite=int(sure.sum()),unknown=int(unknown.sum()),lower=sure.mean(),upper=(sure|unknown).mean(),censored=(~h.event).sum()))
    for name,rs in [('cell_metrics',sums),('interval_by_cell',interval),('repair_by_cell',noise),('factual_prefix',hs)]:
        df=pd.DataFrame(rs);output(df,dest/(name+'.csv'))
        if 'arm' in df:output(df[df.protocol=='all'].groupby('arm').mean(numeric_only=True).reset_index(),dest/(name+'_macro.csv'))
    write(dest/'scope.json',dict(cells=sorted(d.cell.unique()),landmarks=len(d),events=int(d.event.sum()),histories=d.id.nunique(),event_histories=d.loc[d.event,'id'].nunique(),frozen_route=route))
if __name__=='__main__':main()
