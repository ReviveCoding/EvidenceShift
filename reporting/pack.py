from pathlib import Path
import zipfile,duckdb,sys,os,pandas as pd,gc,hashlib,json,platform
D=Path(__file__).parent;ROOT=Path.cwd();H=ROOT/'es_run38';O=H/'out';STAGE=D/'portable';STAGE.mkdir(exist_ok=True)
dest=ROOT/'outputs/es38_results_20261120/EvidenceShift_38_Experiment_Reproduction.zip'
mode=sys.argv[1]
def include(z,f,name=None):
 if not f.is_file() or '__pycache__' in f.parts or f.suffix in ('.pyc','.so'):return
 a=str(name or f.relative_to(ROOT));stored=any(a.endswith(v) for v in ['.parquet','.gz','.npz','.xlsx','.ubj','.pt','.joblib'])
 z.write(f,a,compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED,compresslevel=2 if not stored else None)
def putdf(tab,f,name,tagrows=None):
 p=STAGE/(name+'.parquet')
 if not p.exists():
  if f is not None:tab=pd.read_pickle(f)
  if tagrows is not None:tab.insert(0,'source_row',range(len(tab)))
  for c in tab.columns:
   if str(tab[c].dtype) in ['str','string']:tab[c]=tab[c].astype(object)
  db=duckdb.connect();db.execute('SET threads=1');db.register('frame0',tab);db.execute("COPY frame0 TO ? (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 12000)",[str(p)]);db.close()
 return p
def tree(z,path,pattern='*'):
 for f in sorted(path.rglob(pattern)):include(z,f)
if mode=='base':
 with zipfile.ZipFile(dest,'w',allowZip64=True,compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
  for f in sorted((H/'cache').rglob('*')):
   if f.suffix in ['.pkl','.npz','.json','.gz']:include(z,f)
  for directory in ['es_standard/src','es_standard/config','es_standard/inputs','es_standard/results','es_improve/src','es_improve/config','es_final/study/src','es_final/study/config','es_final/base/es3_run/src','es_final/base/es3_run/config','es_final/base/es2_input/v1']:
   tree(z,ROOT/directory)
  for name in ['B0005','B0006','RW3','RW4','RW13','RW17']:include(z,ROOT/('es_improve/work/battery/'+name+'.pkl'))
  for file in ['es_improve/results/dispatch/assets.csv.gz','es_improve/results/selector/repeat_roots.csv.gz','es_improve/results/tails/bands.csv.gz','es_final/base/es3_work/model/numeric.pkl','es_standard/requirements.txt','es_run38/out/sources_calce.json','es_run38/out/replay.json','outputs/es_protocol_20261120/EvidenceShift_Experiment_Protocol_KO.md','outputs/es_protocol_20261120/EvidenceShift_Experiment_Registry.xlsx']:
   include(z,ROOT/file)
  # Archived filenames retain their exact spelling.
  for p in (ROOT/'outputs/es_protocol_20261120').glob('*.xlsx'):
   if str(p.relative_to(ROOT)) not in z.namelist():include(z,p)
  for p in (ROOT/'es_improve/results').glob('*manifest*'):include(z,p)
  tree(z,O/'policy')
 print('static ZIP bytes',dest.stat().st_size,flush=True)
elif mode in ['nasa','external']:
 for name in ['point','extras','RC','electro','support']+['bands_'+u for u in ['P1','e12','es']]:
  f=O/(mode+'_'+name+'.pkl');p=putdf(None,f,mode+'_'+name,True);print(p.name,p.stat().st_size,flush=True);gc.collect()
 if mode=='nasa':putdf(None,O/'sibling22_bands.pkl','sibling22_bands')
 for f in sorted((O/'stress').glob(mode+'_*.pkl')):putdf(None,f,'stress_'+f.stem)
else:
 with zipfile.ZipFile(dest,'a',allowZip64=True,compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
  tree(z,H/'src');tree(z,H/'locks');tree(z,O/'tables')
  for nm in ['battery/service_lock.json','battery/predictions.csv.gz','onset/thresholds.json','onset/at_start.csv.gz']:include(z,ROOT/'es_improve/results'/nm)
  for pf in (O/'net').glob('*_timing.json'):
   if 'shuffled_direct' not in pf.name:include(z,pf)
  for p in O.glob('*.csv*'):include(z,p)
  for p in (O/'net').glob('*.npz'):
   if 'shuffled_direct' not in p.name:include(z,p)
  include(z,H/'external_lock.json');include(z,H/'source_versions.json');include(z,O/'schema_repair.json');include(z,D/'README_KO.md','README_KO.md')
  for f in sorted((D/'derivations').glob('*')):include(z,f,'reporting/'+f.name)
  for f in [D/'registry.json',D/'prepare_tables.py',D/'summary.mjs',D/'report.py',D/'pack.py']:include(z,f,'reporting/'+f.name)
  index={i.filename:{'size':i.file_size,'crc32':f'{i.CRC:08x}'} for i in z.infolist()};assert len(index)==len(z.namelist());z.writestr('artifact_index.json',json.dumps(index,ensure_ascii=False,indent=1))
 detail=dest.with_name('EvidenceShift_38_Row_Predictions.zip')
 if not detail.is_symlink() and not detail.exists():detail.symlink_to(D/detail.name)
 with zipfile.ZipFile(detail,'w',allowZip64=True,compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
  for f in sorted(STAGE.glob('*.parquet')):include(z,f,'predictions/'+f.name)
  for name in ['nasa_donors.npz','external_donors.npz','F6_oof_donors.npz']:include(z,O/name)
  include(z,D/'README_KO.md','README_KO.md')
  index={i.filename:{'size':i.file_size,'crc32':f'{i.CRC:08x}'} for i in z.infolist()};assert len(index)==len(z.namelist());z.writestr('prediction_index.json',json.dumps(index,ensure_ascii=False,indent=1))
 print('archive bytes',dest.stat().st_size,detail.stat().st_size,flush=True)
