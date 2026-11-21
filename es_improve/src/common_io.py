from pathlib import Path
import hashlib, json, os, sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRIOR = Path(os.environ.get("ES_PRIOR", ROOT.parent / "es_final")).resolve()
RAW = Path(os.environ.get("ES_OLD_RAW", ROOT.parent / "es_raw")).resolve()
UP = PRIOR / "base"
sys.path.insert(0, str(PRIOR / "study/src"))
def persist(frame, name):
    p = ROOT / "results" / name
    p.parent.mkdir(exist_ok=True, parents=True)
    frame.to_csv(p, index=False, float_format="%.12g")
def save(obj, name):
    p = ROOT / name
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=lambda x:x.item())+"\n")
def seed(s):
    return int.from_bytes(hashlib.sha256(str(s).encode()).digest()[:4],"big")
def digest(p):
    with Path(p).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def bootstrap(d, reps=5000):
    values=np.asarray(d,float)
    rng=np.random.default_rng(417211)
    v=np.concatenate([values[rng.integers(0,len(values),(min(64,reps-j),len(values)))].mean(1) for j in range(0,reps,64)])
    return np.quantile(v,[.025,.05,.95,.975])
