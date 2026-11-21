"""Paths and immutable upstream study configuration."""
import os, sys, json, hashlib
from pathlib import Path
import numpy as np
HOME=Path(__file__).resolve().parents[1]
V1=Path(os.environ.get('EVIDENCESHIFT_V1',HOME.parent/'es2_input/v1')).resolve()
RAW=Path(os.environ.get('EVIDENCESHIFT_RAW',HOME.parent/'es_raw')).resolve()
WORK=Path(os.environ.get('EVIDENCESHIFT_WORK',HOME.parent/'es3_work')).resolve()
OUT=HOME/'results'; MODELS=WORK/'model'
for path in [WORK,MODELS,OUT]:path.mkdir(exist_ok=True,parents=True)
os.environ['ES_WORK']=str(V1/'models');os.environ['ES_RAW']=str(RAW)
sys.path.insert(0,str(V1/'src'))
SPEC=json.loads((HOME/'config/preregistered.json').read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,data):
    Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,default=lambda a:a.item() if isinstance(a,np.generic) else str(a))+'\n')
def assert_design():
    assert sha(HOME/'config/preregistered.json')==json.loads((HOME/'config/design_lock.json').read_text())['sha256']
assert_design()
