from pathlib import Path
import hashlib,zipfile,json,urllib.request,os,tarfile,sys
from urllib.parse import quote
HERE=Path(__file__).resolve().parent
def fetch(url,dst,algorithm,expected):
    def check(f):
        with f.open('rb') as h:return hashlib.file_digest(h,algorithm).hexdigest()==expected
    if dst.exists() and check(dst):return
    part=dst.with_suffix(dst.suffix+'.partial')
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'EvidenceShift-repro/1.0'}),timeout=180) as src,part.open('wb') as f:
        while block:=src.read(1024*1024):f.write(block)
    if not check(part):raise ValueError(f'Checksum mismatch: {dst.name}')
    part.replace(dst)
def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--with-qwen',action='store_true');args=ap.parse_args()
    raw=Path(os.environ.get('EVIDENCESHIFT_RAW',HERE.parent/'raw'));raw.mkdir(exist_ok=True,parents=True)
    base=Path(os.environ.get('ES_BASE',HERE.parent/'base'));base.mkdir(exist_ok=True,parents=True)
    if not (base/'es3_run/config/nasa_index.json').exists():
        with zipfile.ZipFile(HERE.parent/'upstream/EvidenceShift_Research_Transfer_Reproduction.zip') as z:z.extractall(base)
    manifest=json.loads((HERE/'SOURCE_MANIFEST.json').read_text())
    files=json.loads((base/'es3_run/config/nasa_index.json').read_text())['files']
    for item in files:
        group=item['key'].split('.')[0]
        if group in manifest['NASA_groups']:
            dest=raw/f'randomwalk_set{group}.zip';md5=item['checksum'].split(':')[1]
            try:fetch(item['links']['self'],dest,'md5',md5)
            except (OSError,ValueError):
                public='https://zenodo.org/records/15277374/files/'+quote(item['key'])+'?download=1'
                fetch(public,dest,'md5',md5)
    archived=json.loads((HERE/'results/released_sources/verified.json').read_text())['source_archives']
    for dest,url in manifest['archives'].items():fetch(url,raw/dest,'sha256',archived[dest])
    if args.with_qwen:
        m=json.loads((base/'es3_run/results/qwen/base_model_source.json').read_text());md=raw/'qwen_hf';md.mkdir(exist_ok=True)
        for f in m['files']:
            url='https://huggingface.co/'+m['repo']+'/resolve/'+m['revision']+'/'+quote(f['name'])
            fetch(url,md/f['name'],'sha256',f['sha256'])
if __name__=='__main__':main()
