"""Compare the current native donor implementation against a restored frozen study."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import duckdb
import numpy as np

from check_primary import ROOT, SEEDS, borrow


def reference(study):
    src = study / "es_run38/src"
    lock = json.loads((study / "es_run38/external_lock.json").read_text())["scripts"]
    for name in ("borrow.py", "borrowing.cpp"):
        with (src / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != lock[name]:
                raise ValueError(f"original source hash mismatch for {name}")
    subprocess.run(["c++", "-O3", "-std=c++17", "-fPIC", "-shared", str(src / "borrowing.cpp"),
                    "-o", str(study / "es_run38/cache/borrow.so")], check=True)
    sys.path.insert(0, str(src))
    spec = importlib.util.spec_from_file_location("frozen_borrow", src / "borrow.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.borrow


def compare(original, rows, **options):
    old = original(rows, **options)
    new = borrow(rows, **options)
    for a, b in zip((*old[:2], *old[2]), (*new[:2], *new[2]), strict=True):
        if a is None or b is None:
            if a is not b:
                raise AssertionError("donor output missing")
        else:
            np.testing.assert_array_equal(a, b, strict=True)


def check_archive_panels(study, choice):
    # The NASA export uses next-episode availability. CALCE also records release times.
    with duckdb.connect() as db:
        for tag in ("nasa", "external"):
            extra_columns = "issued, released," if tag == "external" else ""
            query = f"""SELECT source_row, cell, id, landmark, protocol, event, target_s,
                        Q, Ibar, t, ah, v, i60, i300, previous_cap, temp, missing_temp,
                        {extra_columns} qhat, ihat, xgb_residual, P1, P1_s17, P1_s42, P1_s97
                        FROM read_parquet(?) ORDER BY source_row"""
            path = study / "predictions" / f"{tag}_point.parquet"
            rows = db.execute(query, [str(path)]).df()
            with np.load(study / "es_run38/out/net" / f"{tag}_state15.npz") as archive:
                states = archive["pr"]
            for _, cell in rows.groupby("cell", sort=False):
                forecasts = []
                for idx, seed in enumerate(SEEDS):
                    center, scale = choice["state_scalers"][f"{seed}_{choice['epoch']}"]
                    coords = (states[idx, cell.source_row, 2:4] - center) / scale
                    forecast = borrow(cell, coords=coords)[0]
                    np.testing.assert_array_equal(forecast, cell[f"P1_s{seed}"].to_numpy())
                    forecasts.append(forecast)
                np.testing.assert_array_equal(np.mean(forecasts, axis=0), cell.P1.to_numpy())
            print(f"{tag}: all three seed forecasts and their ensemble match on {len(rows):,} rows.")


def run(study, repeats):
    original = reference(study)
    with duckdb.connect() as db:
        rows = db.execute("SELECT * FROM read_parquet(?) ORDER BY source_row",
                          [str(ROOT / "data/calce_replay/*.parquet")]).df()
    choice = json.loads((ROOT / "data/state15_choice.json").read_text())
    states = {}
    for seed in SEEDS:
        med, scale = choice["state_scalers"][f"{seed}_{choice['epoch']}"]
        xy = rows[[f"charge_state_{seed}", f"polarization_state_{seed}"]].to_numpy()
        states[seed] = (xy - med) / scale
        compare(original, rows, coords=states[seed], save=True)
    sample = rows.iloc[:650]
    for method in range(10):
        for coordinates in (None, states[42][:len(sample)]):
            for cap, delay, save in [(0, 0, False), (3, 0, True), (4, 1, True),
                                     (19, 3, False), (64, 0, True)]:
                compare(original, sample, method=method, coords=coordinates, cap=cap,
                        delay=delay, perm=20, save=save)
    print("Predictions, support statistics, donor values, weights and IDs match the frozen kernel.")
    def timed(fn):
        start = time.perf_counter()
        for method in (0, 2, 3):
            fn(rows, method=method, coords=states[42], save=False)
        return time.perf_counter() - start

    implementations = [("original", original), ("optimized", borrow)]
    for _, fn in implementations:
        timed(fn)
    timings = {key: [] for key, _ in implementations}
    for cycle in range(repeats):
        for key, fn in (implementations if cycle % 2 == 0 else reversed(implementations)):
            timings[key].append(timed(fn))
    for key, samples in timings.items():
        print(f"{key}: {statistics.median(samples):.6f} s median, samples {samples}")

    check_archive_panels(study, choice)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_study", type=Path)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    run(args.original_study.resolve(), args.repeats)
