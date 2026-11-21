from pathlib import Path
from http.client import IncompleteRead
import hashlib, json, time, urllib.request, concurrent.futures, zipfile
HERE=Path(__file__).resolve().parents[1]; BASE=Path('/tmp/evidence38_external')
URL='https://web.calce.umd.edu/batteries/data/'
NAMES=[f'CS2_{i}' for i in (8,21,33,34,35,36,37,38,3,9,7,5,6,24,25)]+[f'SP2_{temp}C_{p}' for p in ['DST','FUDS','US06','BJDST'] for temp in [0,25,45]]
def download(name):
 p=BASE/(name+'.zip');tmp=p.with_suffix('.part')
 for n in range(3):
  try:
   if not p.exists():
    with urllib.request.urlopen(URL+p.name,timeout=90) as res,tmp.open('wb') as f:
     while chunk:=res.read(512*1024): f.write(chunk)
    if not zipfile.is_zipfile(tmp): raise ValueError('not ZIP')
    tmp.replace(p)
   with p.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
   with zipfile.ZipFile(p) as z: count=len(z.namelist())
   print(name,p.stat().st_size,count,flush=True)
   return dict(name=name,url=URL+p.name,bytes=p.stat().st_size,sha256=sha,members=count)
  except Exception as e: err=f'{type(e).__name__}: {e}';time.sleep(n+1)
 print(name,err,flush=True);return dict(name=name,error=err)
if __name__=='__main__':
 BASE.mkdir(parents=True,exist_ok=True)
 with concurrent.futures.ThreadPoolExecutor(4) as pool: info=list(pool.map(download,NAMES))
 (HERE/'out/sources_calce.json').write_text(json.dumps(info,indent=2))
