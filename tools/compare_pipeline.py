"""Compare frozen and optimized CPU pipelines using two restored study directories."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd


def fingerprint(value):
    if value is None:
        return None
    array = np.ascontiguousarray(value)
    return [list(array.shape), str(array.dtype), hashlib.sha256(array.view(np.uint8)).hexdigest()]


def snapshot(study, work):
    import duckdb
    import torch

    sys.path[:0] = [str(study / "es_run38/src"), str(study / "es_standard/src")]
    import metrics
    import neural
    import points
    import shared
    import stages

    output = {}

    def record(key, value):
        output[key] = fingerprint(value)

    def read(tag, columns):
        path = study / "predictions" / f"{tag}.parquet"
        return db.execute(f"SELECT {columns} FROM read_parquet(?) ORDER BY source_row", [str(path)]).df()

    with duckdb.connect() as db:
        panels = ("nasa", "external")
        fields = ", ".join(["cell", "id", "landmark", *neural.FEAT])
        frame = pd.concat([read(f"{panel}_point", fields) for panel in panels], ignore_index=True)
        record("sequences", shared.sequence(frame, frame[neural.FEAT].to_numpy()))
        order = np.random.default_rng(17).permutation(len(frame))[:11021]
        mixed = frame.iloc[order]
        record("interleaved_sequences", shared.sequence(mixed, mixed[neural.FEAT].to_numpy()))
        keys, features = stages.richwave(frame.cell.unique())
        record("waveform_rows", pd.util.hash_pandas_object(keys, index=False).to_numpy())
        record("waveform_features", features)
        del features, frame

        points.OUT = work
        read("nasa_point", "panel").to_pickle(work / "nasa_base.pkl")
        alternatives = ("state14", "aux", "moment", "free", "slow", "fast")
        for panel in panels:
            timestamps = "issued, released," if panel == "external" else ""
            fields = ("source_row, cell, id, landmark, protocol, event, target_s, Q, Ibar, t, "
                      "ah, v, i60, i300, previous_cap, temp, missing_temp, "
                      + timestamps + "qhat, ihat, xgb_residual")
            rows = read(f"{panel}_point", fields)
            archived = read(f"{panel}_extras", ", ".join(["source_row", *alternatives]))
            np.testing.assert_array_equal(archived.source_row, rows.source_row)
            for name in alternatives:
                states = points.keynet(panel, name, rows)
                forecast, _, seeds = points.state(rows, states, name)
                np.testing.assert_array_equal(forecast, archived[name].to_numpy())
                record(f"{panel}/{name}/seeds", seeds)

            sample = rows.iloc[:550]
            states = points.keynet(panel, "state15", rows)[:, :len(sample)]
            for label, scaler in (("fitted", None), ("supplied", states[:, :, 2:4])):
                tag = f"{panel}_{label}"
                values = points.state(sample, states, tag=tag, archive=True, scaler=scaler)
                for field, value in zip(("forecast", "support", "seeds"), values, strict=True):
                    record(f"{tag}/{field}", value)
                with np.load(work / f"{tag}_donors.npz") as donors:
                    for field in donors.files:
                        record(f"{tag}/{field}", donors[field])

    metrics.RPT = work
    metrics.policy_metrics()
    for name in ("policy_paired.csv", "policy_summary.csv"):
        with (work / name).open("rb") as source:
            output[name] = hashlib.file_digest(source, "sha256").hexdigest()
        pd.testing.assert_frame_equal(pd.read_csv(work / name),
                                      pd.read_csv(study / "es_run38/out/tables" / name),
                                      check_exact=False, rtol=1e-12, atol=1e-12)

    _, wave, features, targets, mask = neural.bank(["B0005"])
    for mode in neural.MODES:
        for seed in neural.SEEDS:
            key = f"{mode}/{seed}"
            lock = study / "es_run38/locks/neural" / f"{mode}_{seed}_all"
            scale = [np.asarray(v, dtype=np.float32) for v in json.loads((lock / "scale.json").read_text())]
            data = neural.prep(wave[:48], features[:48], targets[:48], mask[:48], scale)
            model = neural.Model(mode)
            model.load_state_dict(torch.load(lock / "12.pt", weights_only=True))
            model.train()
            opt = torch.optim.Adam(model.parameters(), lr=.001)
            prediction = model(data[0], data[1], data[6], data[7])
            for index, value in enumerate(prediction):
                record(f"{key}/output/{index}", None if value is None else value.detach().numpy())
            loss = neural.loss(model, data, scale)
            loss.backward()
            record(f"{key}/loss", loss.detach().numpy())
            for name, param in model.named_parameters():
                record(f"{key}/gradient/{name}", None if param.grad is None else param.grad.numpy())
            opt.step()
            for name, param in model.named_parameters():
                record(f"{key}/step/{name}", param.detach().numpy())
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("optimized", type=Path)
    parser.add_argument("--snapshot", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.snapshot:
        result = snapshot(args.original.resolve(), args.optimized.resolve())
        (args.optimized / "snapshot.json").write_text(json.dumps(result))
        return
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with tempfile.TemporaryDirectory() as directory:
        snapshots = []
        for name, study in (("original", args.original), ("optimized", args.optimized)):
            work = Path(directory) / name
            work.mkdir()
            kernel = study / "es_run38"
            subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC", str(kernel / "src/borrowing.cpp"),
                            "-o", str(kernel / "cache/borrow.so")], check=True)
            subprocess.run([sys.executable, __file__, str(study), str(work), "--snapshot"], env=env, check=True)
            snapshots.append(json.loads((work / "snapshot.json").read_text()))
        before, after = snapshots
        different = sorted(key for key in before.keys() | after.keys()
                           if key not in before or key not in after or before[key] != after[key])
        if different:
            raise ValueError(f"Pipeline parity failed for {different}")
        print(f"{len(before)} matching outputs across feature extraction, forecasts, policy evaluation and Adam updates.")


if __name__ == "__main__":
    main()
