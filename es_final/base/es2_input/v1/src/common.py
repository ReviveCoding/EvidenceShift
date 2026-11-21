from pathlib import Path
import hashlib, json, os
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results"
WORK = Path(os.environ.get("ES_WORK", ROOT.parent / "es_work"))
RAW = Path(os.environ.get("ES_RAW", ROOT.parent / "es_raw"))
for directory in (RESULT, WORK, RAW):
    directory.mkdir(parents=True, exist_ok=True)

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item() if isinstance(x, np.generic) else str(x)) + "\n", encoding="utf-8")

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
