"""Declare the numeric schema for empty external trace tables, preserving every populated table and row."""
from pathlib import Path
import hashlib,json
from datetime import datetime,timezone
import pandas as pd
root=Path.cwd()/'es_run38';audit=[]
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for fn in ['rows.pkl','start.pkl']:
 ref=pd.read_pickle(root/'cache/CS2-35'/fn);files=[p for p in (root/'cache').glob('*/'+fn) if p.parent.name.startswith(('CS2-','SP2_'))]
 for p in files:
  t=pd.read_pickle(p)
  if len(t) or t.dtypes.equals(ref.dtypes):continue
  assert t.columns.equals(ref.columns);before=sha(p);new=t.astype(ref.dtypes.to_dict());assert len(new)==0
  tmp=p.with_suffix('.repair');new.to_pickle(tmp);tmp.replace(p)
  audit.append(dict(file=str(p.relative_to(root)),rows_before=0,rows_after=0,sha_before=before,sha_after=sha(p)))
out=root/'out/schema_repair.json'
if audit or not out.exists():out.write_text(json.dumps({'repair_utc':datetime.now(timezone.utc).isoformat(),'records':audit,'changed_nonempty_rows':0,'stage':'first external input physical-features call stopped before predictions were produced'},indent=2))
print('normalized empty tables',len(audit))
