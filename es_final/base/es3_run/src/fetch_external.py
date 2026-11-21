"""Retrieve identically published NASA archives and verify upstream MD5 and content length."""
import os,shutil,hashlib,json,sys,urllib.request,urllib.parse,time
from concurrent.futures import ThreadPoolExecutor
from study import RAW,HOME
def get(entry):
    ident=int(entry['key'].split('.')[0]);dst=RAW/f'randomwalk_set{ident}.zip'
    for attempt in range(3):
        try:
            if not dst.exists():
                url=entry['links']['self'];temp=dst.with_suffix('.part')
                request=urllib.request.Request(url,headers={'User-Agent':'EvidenceShift-research/1.0'})
                with urllib.request.urlopen(request,timeout=50) as r,temp.open('wb') as f:shutil.copyfileobj(r,f)
                if temp.stat().st_size!=entry['size']:raise ValueError('size mismatch')
                with temp.open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()==entry['checksum'].split(':')[-1]
                temp.replace(dst)
            with dst.open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()==entry['checksum'].split(':')[-1]
            print('verified',ident,dst.stat().st_size,flush=True);return
        except Exception as e:
            print('retry',ident,type(e).__name__,str(e)[:160],flush=True)
            if attempt==2:raise
            time.sleep(2)
if __name__=='__main__':
    source=HOME/'config'/'nasa_index.json'
    entries=json.loads(source.read_text())['files']
    ids=[int(s) for s in sys.argv[1:]] or [1,3,4,6]
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(get,[e for e in entries if int(e['key'].split('.')[0]) in ids]))
