from pathlib import Path
import pandas as pd,numpy as np
root=Path('es_run38');f=root/'out/external_point.pkl'
if f.exists():d=pd.read_pickle(f);d=d[d.panel=='X8']
else:d=pd.concat([pd.read_pickle(Path('/tmp/es38_point_parts')/f'CS2-{i}/external_point.pkl') for i in [8,21,33,34,35,36,37,38]],ignore_index=True)
d=d[d.event].copy();d['instrument_load']=np.where(d.cell.isin(['CS2-8','CS2-21']),'CADEX_0.5C',np.where(d.cell.isin(['CS2-33','CS2-34']),'Arbin_0.5C','Arbin_1C'))
d['history_group']=np.select([d.history<4,d.history<19],['0-3','4-18'],default='19+')
rows=[]
for scope,sub in [('all',d)]+[(str(h),g) for h,g in d.groupby('history_group')]:
 for (typ,c),g in sub.groupby(['instrument_load','cell']):
  row={'history':scope,'instrument_load':typ,'cell':c,'obs':len(g),'mean_signed_Q_Ah':(g.qhat-g.Q).mean(),'mean_signed_I_A':(g.ihat-g.Ibar).mean(),'P1_signed_seconds':(g.P1-g.target_s).mean(),'source_missing_T':float(g.missing_temp.mean())}
  for m in ['P1','e12','xgb_residual__full','e06','e07','e05','cap0','cap4','cap19','P1_s17','P1_s42','P1_s97']:row[m]=(g[m]-g.target_s).abs().mean()
  rows.append(row)
r=pd.DataFrame(rows);r.to_csv(root/'out/tables/X8_instrument_history_cells.csv',index=False);grp=r.groupby(['history','instrument_load']);out=grp.agg(cells=('cell','nunique'),observed=('obs','sum'),**{x:(x,'mean') for x in r.columns if x not in ['history','instrument_load','cell','obs']}).reset_index();out.to_csv(root/'out/tables/X8_instrument_history.csv',index=False)
print(out[out.history=='all'][['instrument_load','P1','xgb_residual__full','e07','e05','mean_signed_Q_Ah','mean_signed_I_A','source_missing_T']].round(3).to_string(index=False))
