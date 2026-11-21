"""Download only the requested public inputs to ES_RAW; verify frozen content identity before use."""
import argparse,hashlib,json,shutil,urllib.request as u
from pathlib import Path
from common import ROOT,RAW,RESULT,digest
def take(name,url,expected=None):
    path=RAW/name;path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and (not expected or digest(path)==expected):return
    temp=path.with_suffix(path.suffix+'.partial')
    with u.urlopen(u.Request(url,headers={'User-Agent':'EvidenceShift-replication/1.0'}),timeout=120) as r,temp.open('wb') as fp:shutil.copyfileobj(r,fp,1024*1024)
    if expected and digest(temp)!=expected:raise RuntimeError('Source hash mismatch: '+name)
    temp.replace(path)
def main(scope):
    man=json.loads((ROOT/'config/source_manifest.json').read_text())
    for entry in man:
        if scope in ('all',entry['group']):take(entry['local_name'],entry['url'],entry['sha256'])
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('group',choices=['all','nasa','docs','qwen']);main(parser.parse_args().group)
