from pathlib import Path
import numpy as np,pandas as pd,json,sys,zipfile,hashlib
from scipy.stats import binomtest
import duckdb
D=Path(__file__).parent;H=Path('es_run38');O=H/'out';T=O/'tables';dest=Path('outputs/es38_results_20261120')
def check():
 codes=pd.read_csv(T/'experiment_registry.csv');assert set(codes.ID)=={*(f'E{i:02}' for i in range(1,31)),*(f'D{i:02}' for i in range(1,9))} and codes.ID.is_unique
 portable=D/'portable' if (D/'portable').exists() else Path('predictions');pt=portable/'external_point.parquet';db=duckdb.connect()
 table=db.execute("SELECT cell, count(*) AS n,avg(abs(P1-target_s)) AS p1, avg(abs(xgb_residual__full-target_s)) AS xgb,avg(abs(e12-target_s)) AS ah,avg(abs(e06-target_s)) AS last,avg(abs(e07-target_s)) AS med FROM read_parquet(?) WHERE panel='X8' AND event GROUP BY cell ORDER BY cell",[str(pt)]).df()
 parsed=pd.read_csv(T/'external_pairs.csv');pr=parsed[(parsed.panel=='X8')&(parsed.candidate=='P1')].set_index('reference');rng=np.random.default_rng(271020)
 first_group = table.cell.isin(['CS2-8','CS2-21','CS2-33','CS2-34'])
 aa = np.flatnonzero(first_group)
 bb = np.flatnonzero(~first_group)
 assert len(aa)==len(bb)==4
 rep=np.column_stack([rng.choice(xx,(10000,4),replace=True) for xx in [aa,bb]])
 for k,a in [('xgb_residual__full','xgb'),('e12','ah'),('e06','last'),('e07','med')]:
  delta=table.p1.to_numpy()-table[a].to_numpy();lo,hi=np.quantile(delta[rep].mean(1),[.025,.975])
  assert np.allclose([table.p1.mean(),table[a].mean(),delta.mean(),lo,hi],[pr.loc[k,x] for x in ['candidate_mae','reference_mae','delta_s','lo95','hi95']],rtol=1e-8,atol=1e-8)
  assert int((delta<0).sum())==pr.loc[k,'wins']
 auds={}
 for tag in ['nasa','external']:
  a=json.loads((T/(tag+'_audit.json')).read_text());p=portable/(tag+'_point.parquet');ny=db.execute('SELECT count(*), sum(CAST(event AS INTEGER)), count(DISTINCT (cell,id,landmark)) FROM read_parquet(?)',[str(p)]).fetchone();assert tuple(ny)==(a['point_prediction_rows'],a['observed'],a['point_prediction_rows'])
  e=pd.read_csv(T/(tag+'_components.csv'));assert e.max_log_identity.max()<1e-8
  for name in ['interactions','onset_bounds','onset_service','electro_status','historical_intervals']:
   assert len(pd.read_csv(T/(tag+'_'+name+'.csv')))>0
  assert len(pd.read_csv(T/(tag+'_stress_summary.csv')).condition.unique())==12
  duplicate_coordinates = pd.read_csv(T/(tag+'_duplicate_coordinate.csv'))
  assert len(duplicate_coordinates) > 0
  assert duplicate_coordinates.over_tolerance.max() == 0
  auds[tag]=int(ny[0])
 for m in ['state14','state15','aux','moment','free','slow','fast','dense_direct','dense_two','tcn_direct','tcn_two','sparse_direct','sparse_two','sparseTC_direct','sparseTC_two','shuffled_L_direct','shuffled_tcn_direct']:
  assert (H/'locks'/(m+'_choice.json')).is_file()
  for seed in [17,42,97]:
   for ep in [12,36]:assert (H/'locks/neural'/f'{m}_{seed}_all'/f'{ep}.pt').is_file()
  for tag in ['nasa','external']:assert (O/'net'/(tag+'_'+m+'.npz')).is_file()
 pp=pd.read_csv(T/'policy_paired.csv');zc=pp[(pp.phase=='test')&(pp.h==6)&(pp.metric=='cost')&(pp.candidate=='D05')&(pp.reference=='D02')].iloc[0]
 dd=pd.read_csv(O/'policy/assets_test_6_base.csv.gz').pivot(index='asset',columns='arm',values='cost');assert np.isclose(zc.delta,(dd.D05-dd.D02).mean()) and len(dd)==600
 assert len(pd.read_csv(T/'policy_summary.csv').query("phase=='stress'").condition.unique())==17
 r=json.loads((O/'replay.json').read_text());assert r['xgb_residual_max_abs_seconds']==0 and r['n']==40769
 a=json.loads((O/'policy/archived_policy_replay.json').read_text());assert a['Exact31_mismatches']==0 and a['Exact31_roots']==24000
 j=json.loads((H/'external_lock.json').read_text())
 for n,hh in j['models'].items():
  with (H/n).open('rb') as fo:assert hashlib.file_digest(fo,'sha256').hexdigest()==hh,n
 for n,hh in j['scripts'].items():
  with (H/'src'/n).open('rb') as fo:assert hashlib.file_digest(fo,'sha256').hexdigest()==hh,n
 print('registry',len(codes),'primary cells',len(table),'rows',auds,'forecast and CI reconstruction passed, sources',len(j['scripts']))
if __name__=='__main__':check()
