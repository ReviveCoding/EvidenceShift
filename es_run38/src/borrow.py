"""Select charge and load donors within each cell's available discharge history."""

import ctypes as ct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

_LIBRARY = Path(__file__).resolve().parents[1] / "cache" / "borrow.so"
_run = ct.CDLL(str(_LIBRARY)).run
_run.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, *[ct.c_int] * 5, ct.c_double, *[ct.c_void_p] * 5]
_run.restype = None


@dataclass
class PreparedPanel:
    features: np.ndarray
    metadata: np.ndarray
    blocks: list[slice]


def prepare_panel(d):
    """Build a private, reusable work buffer for sequential calls on this panel."""
    n = len(d)
    features = np.ascontiguousarray(np.column_stack((
        d.t, d.ah / d.previous_cap, d.v, d.temp.fillna(28.32155),
        d.missing_temp, d.i60, d.i300,
        np.zeros((n, 2)),
        d.qhat, d.ihat, d.Q, d.Ibar, d.target_s,
        d.xgb_residual if "xgb_residual" in d else np.zeros(n),
    )), dtype=np.float64)

    episode = d.id.str.rsplit("-", n=1).str[-1].astype(int).to_numpy()
    available = episode + 1
    groups = d.groupby("cell", sort=False).indices
    if "issued" in d:
        issued, released = d.issued.to_numpy(), d.released.to_numpy()
        for indices in groups.values():
            times = issued[indices]
            if not np.isfinite(times).all():
                continue
            if (np.diff(times) < 0).any():
                raise ValueError("rows within each cell must be in issue-time order")
            positions = np.searchsorted(times, released[indices], side="left")
            valid = positions < len(indices)
            available[indices] = 10**8
            available[indices[valid]] = episode[indices[positions[valid]]]

    metadata = np.ascontiguousarray(np.column_stack((
        episode, d.landmark, pd.factorize(d.protocol)[0], d.event, available,
    )), dtype=np.int32)
    blocks = []
    for indices in groups.values():
        lo, hi = indices[0], indices[-1] + 1
        if hi - lo != len(indices):
            raise ValueError("all rows from a cell must form a contiguous block")
        blocks.append(slice(lo, hi))
    return PreparedPanel(features, metadata, blocks)


def _check_options(n, method, coords, perm):
    if coords is not None and np.shape(coords) != (n, 2):
        raise ValueError("coords must contain two coordinates per row")
    if method == 8 and perm < 0:
        raise ValueError("perm must be nonnegative for the permuted-donor method")


def borrow_prepared(panel, method=3, coords=None, cap=64, delay=0, perm=1, width=.35, save=False):
    """Set this call's coordinates and return newly allocated forecasts and donor statistics."""
    features, metadata = panel.features, panel.metadata
    n = len(features)
    _check_options(n, method, coords, perm)
    features[:, 7:9] = 0 if coords is None else coords
    predictions = np.zeros(n)
    statistics = np.zeros((n, 6))
    values = weights = ids = None
    if save:
        values = np.zeros((n, 64), dtype=np.float32)
        weights = np.zeros_like(values)
        ids = np.full((n, 64, 2), -1, dtype=np.int32)

    for block in panel.blocks:
        lo = block.start
        _run(block.stop - lo, features[block].ctypes.data, metadata[block].ctypes.data,
             method, int(coords is not None), cap, delay, perm, width,
             predictions[block].ctypes.data, statistics[block].ctypes.data,
             values[block].ctypes.data if save else None,
             weights[block].ctypes.data if save else None,
             ids[block].ctypes.data if save else None)
        if save and lo:
            block_ids = ids[block]
            np.add(block_ids, lo, where=block_ids >= 0, out=block_ids)
    return predictions, statistics, (values, weights, ids)


def borrow(d, method=3, coords=None, cap=64, delay=0, perm=1, width=.35, save=False):
    """Return forecasts, six support statistics, and optional donor values, weights and row IDs."""
    _check_options(len(d), method, coords, perm)
    return borrow_prepared(prepare_panel(d), method, coords, cap, delay, perm, width, save)


def scaled(train, others):
    quartiles = np.nanquantile(train, [.25, .5, .75], axis=0)
    spread = quartiles[2] - quartiles[0]
    return (others - quartiles[1]) / np.where(spread > .000001, spread, 1.)
