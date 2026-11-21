"""Restore the sealed physics/model inputs and the 360 paired response snapshots for offline replay."""
import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    work = Path(os.environ.get('ES_WORK', root.parent/'es_work'))
    work.mkdir(exist_ok=True, parents=True)
    digests = json.loads((root/'results/calibration_lock.json').read_text())['sha256']
    for name in ['policy.pkl','progpy_tables.npz']:
        source = root/'models'/name
        assert hashlib.sha256(source.read_bytes()).hexdigest()==digests[name]
        shutil.copyfile(source,work/name)
    dest = work/'doc_responses'
    dest.mkdir(exist_ok=True)
    with tarfile.open(root/'snapshots/provider_responses.tar.gz') as archive:
        members = archive.getmembers()
        assert len(members)==720
        for member in members:
            path = Path(member.name)
            if not member.isfile() or path.parent!=Path('doc_responses') or path.suffix not in ('.json','.txt'):
                raise ValueError('Unexpected archived path')
            with archive.extractfile(member) as source,(dest/path.name).open('wb') as target:
                shutil.copyfileobj(source,target)
    print('Sealed model and 360 recorded document responses restored.')


if __name__=='__main__':
    main()
