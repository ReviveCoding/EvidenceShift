from metrics import *
from bands import common,flex,anchor
import joblib
def stress(tag):
 root=O/'stress'; rec=[];pairs=[]
 from stress import CONDITIONS
 from candidate_moments import refresh
 refresh(tag)
 for cond in CONDITIONS:
  d=pd.read_pickle(root/(tag+'_'+cond+'.pkl'));b=joblib.load(HERE/'locks/band_P1.joblib');raw,rich,x,a,v=common(d,d.P1.to_numpy(),b)
  l,u=flex(x,b['separate'],False,*raw,a,v,b['separate_bias']);lc,uc=b['rich_tail'];cl,cu=anchor(d.P1.to_numpy(),rich[0]-lc,rich[1]+uc);y=d.target_s.to_numpy()
  for pan,g in d.groupby('panel'):
   for cell,gg in g.groupby('cell'):
    ix=gg.index[gg.event].to_numpy()
    if not len(ix):continue
    for m in ['P1','e05','e12','es','es__full','xgb_residual__full']:
     err=d[m].to_numpy()[ix]-y[ix];rec.append([pan,cell,cond,m,len(ix),abs(err).mean(),err.mean(),np.mean((l[ix]<=y[ix])&(y[ix]<=u[ix])),np.mean((cl[ix]<=y[ix])&(y[ix]<=cu[ix])),np.mean(u[ix]-l[ix]),np.mean(d.effective_support.to_numpy()[ix]==0)])
 s=pd.DataFrame(rec,columns=['panel','cell','condition','model','n','mae','bias','ABCcoverage','CQRcoverage','ABCwidth','insufficient_history_fraction'])
 s.to_csv(RPT/(tag+'_stress_cells.csv.gz'),index=False);s.groupby(['panel','condition','model']).agg(cells=('cell','nunique'),n=('n','sum'),mae=('mae','mean'),bias=('bias','mean'),ABCcoverage=('ABCcoverage','mean'),CQRcoverage=('CQRcoverage','mean'),ABCwidth=('ABCwidth','mean')).reset_index().to_csv(RPT/(tag+'_stress_summary.csv'),index=False)
def sibling():
 s=pd.read_pickle(O/'sibling22_bands.pkl');t=pd.read_pickle(O/'nasa_point.pkl')[KEY+['target_s','event','protocol']]
 d=s.merge(t,on=KEY,validate='many_to_one');rec=[]
 for (p,c,pro),g in d.groupby(['point','cell','protocol']):
  ev=g.event.to_numpy();y=g.target_s.to_numpy()
  if not ev.any():continue
  for arm in ['e21','e22self','e24','e25_separate','cqr_asym_rich','legacy_union']:
   l=g[arm+'_L'].to_numpy();u=g[arm+'_U'].to_numpy();inc=(y>=l)&(y<=u);rec.append([p,c,pro,arm,len(g),ev.sum(),inc[ev].mean(),(u-l).mean(),(u-l+20*np.maximum(l-y,0)+20*np.maximum(y-u,0))[ev].mean(),(l>=900).mean()])
 pd.DataFrame(rec,columns=['point','cell','protocol','model','n','events','coverage','width','score','service_accept']).to_csv(RPT/'sibling22_metrics.csv',index=False)
def meta(tag):
 d=pd.read_pickle(O/(tag+'_point.pkl'));rows=[];g0=d[d.panel=='X8'] if tag=='external' else d
 for (panel,cell,p),g in d.groupby(['panel','cell','protocol']):
  start=pd.read_pickle(HERE/'cache'/cell/'start.pkl');st=start[start.protocol==p];hist=d.loc[g.index,'history']
  rows.append([panel,cell,p,len(st),int((st.nland==0).sum()),int((st.event&(st.nland==0)).sum()),len(g),int(g.event.sum()),int((~g.event).sum()),int((hist<4).sum()),float(g.missing_temp.mean())])
 seen={(row[1],row[2]) for row in rows}
 candidates=sorted((HERE/'cache').iterdir()) if tag=='external' else [HERE/'cache'/name for name in PANELS]
 for path in candidates:
  cell=path.name
  if not (path/'start.pkl').exists() or (tag=='external' and not cell.startswith(('CS2-','SP2_'))):continue
  st=pd.read_pickle(path/'start.pkl')
  for pro,z in st.groupby('protocol'):
   if (cell,pro) not in seen:rows.append([z.panel.iloc[0],cell,pro,len(z),int((z.nland==0).sum()),int((z.event&(z.nland==0)).sum()),0,0,0,0,np.nan])
  if st.empty and not any(c==cell for c,_ in seen):
   pan=PANELS.get(cell,'XD' if cell.startswith('SP2_') else {'CS2-3':'X2','CS2-9':'X2','CS2-7':'X1','CS2-5':'P4','CS2-6':'P4','CS2-24':'P4','CS2-25':'P4'}.get(cell,'X8'))
   rows.append([pan,cell,'dynamic' if cell.startswith('SP2_') else 'constant',0,0,0,0,0,0,0,np.nan])
 pd.DataFrame(rows,columns=['panel','cell','protocol','starts','no_landmark','early_observed','landmarks','observed','censored','fallback','temperature_missing_fraction']).to_csv(RPT/(tag+'_denominators.csv'),index=False)
 if tag!='external':return
 xs=d[d.panel=='X8'];rr=[]
 for c,g in xs[xs.event].groupby('cell'):
  for m in ['P1','e12','xgb_residual__full','e06','e07']:
   rr.append([c,'0.5C' if c in ['CS2-8','CS2-21','CS2-33','CS2-34'] else '1C',len(g),m,(g[m]-g.target_s).abs().mean()])
 pd.DataFrame(rr,columns=['cell','load','observed','model','mae']).to_csv(RPT/'X8_each_cell.csv',index=False)
def policy_more():
 pol=O/'policy';dfs=[]
 for h in [1,3]:
  a=pd.read_csv(pol/f'finite_continuous_{h}.csv.gz');b=pd.read_csv(pol/f'assets_test_{h}_base.csv.gz').query("arm=='D07'")
  x=a.merge(b,on='asset',suffixes=('_dp','_d07'));g=pd.read_csv(pol/f'finite_tree_{h}.csv.gz')
  dfs.append([h,len(x),g.finite_tree_value.mean(),(g.myopic_query!=g.optimal_query).mean(),g.root_regret.mean(),x.cost_dp.mean(),x.cost_d07.mean(),x.complete_dp.mean(),x.complete_d07.mean(),x.eod_dp.mean(),x.eod_d07.mean()])
 pd.DataFrame(dfs,columns=['h','assets','finite_optimal_expected_cost','root_type_disagreement','finite_myopic_regret','continuous_cost_DP','continuous_cost_D07','continuous_complete_DP','continuous_complete_D07','continuous_eod_DP','continuous_eod_D07']).to_csv(RPT/'finite_tree_and_continuous.csv',index=False)
 a=pd.read_csv(pol/'quadrature_jobs_32.csv.gz');b=pd.read_csv(pol/'quadrature_jobs_128.csv.gz');j=a.merge(b,on=['arm','asset','job'],suffixes=('_32','_128'));j['query_flip']=j.query_32!=j.query_128;j['action_flip']=j.action_32!=j.action_128
 j.groupby('arm').agg(jobs=('job','size'),query_change=('query_flip','mean'),action_change=('action_flip','mean')).reset_index().to_csv(RPT/'quadrature_sensitivity.csv',index=False)
if __name__=='__main__':
 for mode in sys.argv[2:]:globals()[mode]() if mode in ['sibling','policy_more'] else globals()[mode](sys.argv[1])
