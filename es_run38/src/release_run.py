from pathlib import Path
import sys,os,json,time,hashlib,subprocess,concurrent.futures
from datetime import datetime,timezone
H=Path(__file__).resolve().parents[1];ROOT=H.parent;SRC=H/'src';LOG=H/'log';OUT=H/'out';LO=H/'locks';PY=sys.executable
def wait(path):
 while not path.is_file():time.sleep(4)
def mainprocess(name,script,*args):
 path=LOG/(name+'.log')
 with path.open('a') as f:
  r=subprocess.run([PY,str(SRC/script),*args],stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError(f'{name} exit {r.returncode}, see {path}')
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def runpool(items,n=2):
 with concurrent.futures.ThreadPoolExecutor(n) as ex:
  fs=[ex.submit(mainprocess,*i) for i in items]
  for f in fs:f.result()
def prepare():
 wait(LO/'band_es.joblib');wait(LO/'RC.json');wait(LO/'onset.joblib')
 mainprocess('ready_final','ready_nets.py','nasa');mainprocess('extras_nasa','points.py','extras','nasa')
 for p in ['dense_hgb.joblib','band_P1.joblib','band_e12.joblib','band_es.joblib']:wait(LO/p)
 hashes={str(f.relative_to(H)):sha(f) for f in sorted(LO.rglob('*')) if f.is_file() and not any(part.startswith('shuffled_direct_') for part in f.parts) and (f.suffix in ['.pt','.joblib','.json'])}
 sources={p.name:sha(p) for p in sorted(SRC.glob('*')) if p.suffix in ('.py','.cpp')}
 cfg={'signed_at_utc':datetime.now(timezone.utc).isoformat(),'protocol_sha256':sha(ROOT/'outputs/es_protocol_20261120/EvidenceShift_Experiment_Protocol_KO.md'),'models':hashes,'scripts':sources,'panel':'CALCE CS2-8,21,33,34,35,36,37,38','contrast':'P1 minus xgb_residual__full, then P1-Ah, then last and same-protocol median5','recalibration_external':False}
 (H/'external_lock.json').write_text(json.dumps(cfg,indent=2));print('locked',cfg['signed_at_utc'],len(hashes),flush=True)
def runext():
 if not (H/'external_lock.json').exists():raise RuntimeError('missing external freeze')
 mainprocess('external_base','basefit.py','external')
 # Independent frozen prediction and operations share raw traces but do not communicate scores.
 runpool([('external_nets','ready_nets.py','external'),('external_physical','physical.py','external','rc','electro'),('external_onset','onset_new.py','external')],3)
 mainprocess('external_points','points.py','core','external')
 runpool([('external_bands','bands.py','external'),('external_extras','points.py','extras','external')],2)
 mainprocess('external_support','sibling.py','external')
 mainprocess('external_metric','metrics.py','external','score','bandmetrics')
if __name__=='__main__':
 if len(sys.argv)==1:prepare();runext()
 elif sys.argv[1]=='external':runext()
