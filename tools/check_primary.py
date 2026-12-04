"""Replay the frozen three-seed external forecast and its paired cell-level comparisons."""
from pathlib import Path
import json
import sys

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "es_run38/src"))
from borrow import borrow_prepared, prepare_panel

SEEDS = (17, 42, 97)
HALF_C = {"CS2-8", "CS2-21", "CS2-33", "CS2-34"}

FULL_C = {"CS2-35", "CS2-36", "CS2-37", "CS2-38"}
REFERENCES = {"xgb_residual__full", "e12", "e06", "e07"}


def validate_inputs(data, expected):
    if not expected.ref.is_unique or set(expected.ref) != REFERENCES:
        raise ValueError("expected each of the four registered reference models exactly once")
    if set(data.cell) != HALF_C | FULL_C:
        raise ValueError("replay cell IDs do not match the registered CALCE panel")
    row_key = data[["cell", "id", "landmark"]]
    if data.source_row.hasnans or not data.source_row.is_unique or row_key.isna().any().any() or row_key.duplicated().any():
        raise ValueError("replay rows must have complete, unique source and discharge keys")


def main():
    with duckdb.connect() as db:
        data = db.execute("SELECT * FROM read_parquet(?) ORDER BY source_row",
                          [str(ROOT / "data/calce_replay/*.parquet")]).df()
    choice = json.loads((ROOT / "data/state15_choice.json").read_text())
    expected = pd.read_csv(ROOT / "es_run38/out/tables/locked_primary_first.csv")
    validate_inputs(data, expected)
    panel = prepare_panel(data)
    forecasts = []
    for seed in SEEDS:
        center, scale = choice["state_scalers"][f"{seed}_{choice['epoch']}"]
        states = data[[f"charge_state_{seed}", f"polarization_state_{seed}"]].to_numpy()
        forecast, _, _ = borrow_prepared(panel, coords=(states - center) / scale)
        if not np.isfinite(forecast).all():
            raise ValueError(f"nonfinite forecast for seed {seed}")
        np.testing.assert_allclose(forecast, data[f"P1_s{seed}"], rtol=1e-12, atol=1e-9, equal_nan=False)
        forecasts.append(forecast)

    ensemble = np.mean(forecasts, axis=0)
    np.testing.assert_allclose(ensemble, data.P1, rtol=1e-12, atol=1e-9)
    observed = data.loc[data.event].copy()
    observed["ensemble"] = ensemble[data.event]
    models = ["ensemble", *expected.ref]
    per_cell = observed[models].sub(observed.target_s, axis=0).abs().groupby(observed.cell).mean()
    half = per_cell.index.isin(HALF_C)
    if half.sum() != 4 or (~half).sum() != 4:
        raise ValueError("expected four 0.5C cells and four 1C cells")
    rng = np.random.default_rng(271020)
    resamples = np.column_stack([rng.choice(np.flatnonzero(group), (10000, 4)) for group in (half, ~half)])
    for row in expected.itertuples():
        diff = (per_cell.ensemble - per_cell[row.ref]).to_numpy()
        lo, hi = np.quantile(diff[resamples].mean(axis=1), [.025, .975])
        np.testing.assert_allclose(
            [per_cell.ensemble.mean(), per_cell[row.ref].mean(), diff.mean(), lo, hi],
            [row.P1, row.reference, row.delta, row.lo, row.hi], rtol=1e-10, atol=1e-9)
        np.testing.assert_array_equal([len(data), len(observed), len(per_cell), (diff < 0).sum()],
                                      [row.eligible, row.obs, row.cells, row.wins])
    print(f"{len(data):,} forecasts × {len(SEEDS)} seeds, {len(observed):,} observed endpoints, "
          f"{len(per_cell)} cells. All {len(expected)} paired comparisons reproduced.")
    print(f"Equal-cell MAE: {per_cell.ensemble.mean():.2f} s (EvidenceShift), "
          f"{per_cell.xgb_residual__full.mean():.2f} s (history-adjusted XGBoost).")


if __name__ == "__main__":
    main()
