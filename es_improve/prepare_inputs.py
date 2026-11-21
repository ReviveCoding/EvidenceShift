"""Install the exact upstream code and public data identified by the experiment."""
import argparse,hashlib,json,os,zipfile,urllib.parse,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent;PRIOR=Path(os.environ.get('ES_PRIOR',ROOT.parent/'es_final'));RAW=Path(os.environ.get('ES_OLD_RAW',ROOT.parent/'es_raw'))
def fetch(path,url,algo,want):
    def check(x):
        with x.open('rb') as f:return hashlib.file_digest(f,algo).hexdigest()==want
    if path.is_file() and check(path):return
    tmp=path.with_suffix(path.suffix+'.partial');path.parent.mkdir(exist_ok=True,parents=True)
    req=urllib.request.Request(url,headers={'User-Agent':'EvidenceShift-reproduction'})
    with urllib.request.urlopen(req,timeout=180) as a,tmp.open('wb') as b:
        while buf:=a.read(1024*1024):b.write(buf)
    if not check(tmp):raise ValueError(path.name+' failed '+algo)
    tmp.replace(path)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--with-model',action='store_true');ap.add_argument('--code-only',action='store_true');args=ap.parse_args()
    priorzip=ROOT.parent/'upstream/EvidenceShift_Experiment_Code_and_Results.zip'
    if not (PRIOR/'study/src/paths_es.py').exists():
        with zipfile.ZipFile(priorzip) as z:z.extractall(PRIOR)
    base=PRIOR/'base'
    if not (base/'es3_run/config/design_lock.json').exists():
        with zipfile.ZipFile(PRIOR/'upstream/EvidenceShift_Research_Transfer_Reproduction.zip') as z:z.extractall(base)
    if args.code_only:return
    src=json.loads((base/'es2_input/v1/config/source_manifest.json').read_text());idx=json.loads((base/'es3_run/config/nasa_index.json').read_text())['files']
    for f in src:
        if f.get('local_name') in ('aging.zip','randomwalk.zip'):fetch(RAW/f['local_name'],f['url'],'sha256',f['sha256'])
    for f in idx:
        i=f['key'].split('.')[0]
        if i not in ['3','4','5','6','7']:continue
        dest=PRIOR/'raw' if i in ['5','7'] else RAW
        url='https://zenodo.org/records/15277374/files/'+urllib.parse.quote(f['key'])+'?download=1'
        fetch(dest/('randomwalk_set'+i+'.zip'),url,'md5',f['checksum'].split(':')[-1])
    if args.with_model:
        m=json.loads((base/'es3_run/results/qwen/base_model_source.json').read_text())
        for f in m['files']:
            url='https://huggingface.co/'+m['repo']+'/resolve/'+m['revision']+'/'+urllib.parse.quote(f['name'])
            fetch(PRIOR/'raw/qwen_hf'/f['name'],url,'sha256',f['sha256'])
    for f in json.loads((ROOT/'inputs/pypi_manifest.json').read_text()).values():
        fetch(ROOT/'inputs'/f['filename'],f['url'],'sha256',f['digests']['sha256'])
if __name__=='__main__':main()
