"""Shared fixtures. Puts 3_metric_calculator on sys.path so `metrics.*` and its `utils` resolve
the same way they do for main.py and the Module 3 scripts."""
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
METRIC_DIR = REPO_ROOT / "3_metric_calculator"

for p in (str(METRIC_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Keep tests deterministic and independent of which GPU happens to be free.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def make_series(T=300, d=6, windows=((40, 70), (150, 190), (240, 260)), seed=0):
    """Small MTS-AD sample: dimension-wise labels DL, univariate labels L, scores S that peak
    on anomalies, and the set of anomalous dims per window."""
    rng = np.random.default_rng(seed)
    DL = np.zeros((T, d), dtype=np.float64)
    for start, end in windows:
        dims = rng.choice(d, size=rng.integers(1, 3), replace=False)
        DL[start:end, dims] = 1.0
    L = (DL.sum(axis=1) >= 1).astype(np.float64)
    S = rng.uniform(0.0, 0.3, size=T)
    S[L == 1] = rng.uniform(0.6, 1.0, size=int(L.sum()))
    return {"DL": DL, "L": L, "S": S, "T": T, "d": d}


def perfect_dcm(DL, rng):
    """DCM that ranks every truly anomalous dimension above every normal one."""
    T, d = DL.shape
    raw = rng.uniform(0.0, 0.1, size=(T, d)) + DL * 10.0
    return raw / raw.sum(axis=1, keepdims=True)


def worst_dcm(DL, rng):
    """DCM that ranks every truly anomalous dimension at the very bottom."""
    T, d = DL.shape
    raw = rng.uniform(0.5, 1.0, size=(T, d)) * (1.0 - DL) + DL * 1e-6
    return raw / raw.sum(axis=1, keepdims=True)


@pytest.fixture
def series():
    return make_series()
