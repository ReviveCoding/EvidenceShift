from metrics import *
def metrics(tag):
 cf=pd.read_csv(RPT/(tag+'_cell_mae.csv.gz'));cf=cf[cf.scope=='all'];r=[]
 for panel,g in cf.groupby('panel'):
  w=g.pivot(index='cell',columns='model',values='mae');bs=resample(w.index,panel)
  contrasts=[('E15_terminal_by_revision','P1','aux','moment','state14'),('DL_density_by_backbone_direct','dense_direct','sparse_direct','tcn_direct','sparseTC_direct'),('DL_density_by_target_LSTM','dense_two','dense_direct','sparse_two','sparse_direct'),('DL_density_by_target_TCN','tcn_two','tcn_direct','sparseTC_two','sparseTC_direct')]
  for label,a,b,c,d in contrasts:
   if not set([a,b,c,d])<=set(w):continue
   xx=(w[a]-w[b]-w[c]+w[d]).dropna()
   if len(xx)!=len(w):continue
   v=xx.to_numpy();ci=np.quantile(v[bs].mean(1),[.025,.975]) if panel!='XD' else [np.nan,np.nan];r.append([panel,label,'mae',len(w),v.mean(),*ci])
 bands=pd.read_csv(RPT/(tag+'_interval_cells.csv.gz'));bands=bands[bands.scope=='all']
 for panel,g in bands.groupby('panel'):
  for measure in ['coverage','width','score']:
   w=g.pivot(index='cell',columns=['point','arm'],values=measure).dropna()
   if w.empty:continue
   d=(w['P1','e25_separate']-w['P1','cqr_asym_rich'])-(w['e12','e25_separate']-w['e12','cqr_asym_rich'])
   ci=np.quantile(d.to_numpy()[resample(w.index,panel)].mean(1),[.025,.975]) if panel!='XD' else [np.nan,np.nan]
   r.append([panel,'PHT_point_by_ABC_interval',measure,len(w),d.mean(),*ci])
 pd.DataFrame(r,columns=['panel','factorial_contrast','metric','units','interaction','lo','hi']).to_csv(RPT/(tag+'_interactions.csv'),index=False)
 d=pd.read_pickle(O/(tag+'_point.pkl'));data=[]
 for (panel,cell),g in d[d.event].groupby(['panel','cell']):
  for cond,mask in [('all',np.ones(len(g),bool)),('at_least_19',g.history>=19)]:
   z=g[mask]
   if z.empty:continue
   for name in ['cap0','cap1','cap4','cap19','P1','delay1','delay3','e06','e07','xgb_residual__full']:
    data.append([panel,cell,cond,name,len(z),(z[name]-z.target_s).abs().mean()])
 pd.DataFrame(data,columns=['panel','cell','scope','method','n','mae']).to_csv(RPT/(tag+'_common_history.csv'),index=False)
if __name__=='__main__':metrics(sys.argv[1])
