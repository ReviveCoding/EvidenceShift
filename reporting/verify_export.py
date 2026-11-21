"""Read-only output verification for a freshly extracted study reproduction package."""
from pathlib import Path
import hashlib,json,sys
import duckdb,numpy as np,pandas as pd
root=Path(sys.argv[1] if len(sys.argv)>1 else '.');db=duckdb.connect()
path=root/'es_run38';lock=json.loads((path/'external_lock.json').read_text())
for kind in ['models','scripts']:
 for name,expected in lock[kind].items():
  f=path/name if kind=='models' else path/'src'/name
  with f.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==expected,name
x=db.execute("SELECT cell, AVG(ABS(P1-target_s)-ABS(xgb_residual__full-target_s)) as delta FROM read_parquet(?) WHERE event AND panel='X8' GROUP BY cell ORDER BY cell",[str(root/'predictions/external_point.parquet')]).df()
is05=x.cell.isin(['CS2-8','CS2-21','CS2-33','CS2-34']).to_numpy();rng=np.random.default_rng(271020)
assert sum(is05)==sum(~is05)==4
boot=np.column_stack([rng.choice(np.where(v)[0],(10000,4),replace=True) for v in [is05,~is05]])
ci=np.quantile(x.delta.to_numpy()[boot].mean(1),[.025,.975])
published=pd.read_csv(path/'out/tables/external_pairs.csv').query("panel=='X8' and candidate=='P1' and reference=='xgb_residual__full'").iloc[0]
assert np.allclose([x.delta.mean(),*ci],[published.delta_s,published.lo95,published.hi95],atol=1e-8,rtol=1e-8)
print('Verified frozen artifacts, all eight paired cells, the primary effect and its 95% interval.')
