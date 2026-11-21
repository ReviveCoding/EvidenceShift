"""Restore the original full study in a new directory, optionally applying the optimized implementation."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {
    "EvidenceShift_38_Experiment_Reproduction.zip": "8cd155121c4e43ab687b67d4ef62ddd19d0f652487b18c1842b5593a4d61aeeb",
    "EvidenceShift_38_Row_Predictions.zip": "48e80f44fbe89e47718384365b1ea9512ee3a083f5fa0d54509af3b2261eee42",
}


def restore(archives, destination, optimized):
    if destination.exists():
        raise FileExistsError(f"Choose a new study directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        study = Path(temp) / "study"
        study.mkdir()
        for name, expected in ARCHIVES.items():
            with (archives / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"SHA-256 mismatch for {name}")
                with ZipFile(stream) as archive:
                    for member in archive.infolist():
                        target = study / member.filename
                        if target.exists():
                            # Both archives contain their own differently worded README.
                            if member.filename == "README_KO.md":
                                target = study / "README_predictions_KO.md"
                            else:
                                with target.open("rb") as saved, archive.open(member) as incoming:
                                    if hashlib.file_digest(saved, "sha256").digest() != hashlib.file_digest(incoming, "sha256").digest():
                                        raise ValueError(f"Conflicting archive entry: {member.filename}")
                                continue
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(member) as src, target.open("xb") as dst:
                            shutil.copyfileobj(src, dst)
        if optimized:
            for relative in (
                "es_run38/src/borrowing.cpp", "es_run38/src/borrow.py",
                "es_run38/src/points.py", "es_run38/src/stages.py",
                "es_run38/src/metrics.py", "es_run38/src/neural.py",
                "es_standard/src/shared.py",
            ):
                shutil.copyfile(ROOT / relative, study / relative)
        study.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, help="directory containing both original ZIPs")
    parser.add_argument("destination", type=Path, help="new output directory")
    parser.add_argument("--optimized", action="store_true")
    args = parser.parse_args()
    restore(args.archives, args.destination, args.optimized)
    print(args.destination.resolve())
