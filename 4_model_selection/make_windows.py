"""
Windows of every Synthetic series for the selectors (MODEL_SELECTION_PLAN.md, M1/M3), as in 3-MSAD
create_windows_dataset_for_mts.py: each dimension z-normalised over the whole series, then non-overlapping windows of
length w over the whole MTS. When T is not a multiple of w, the first window is X[:w] and the others start at T % w,
so every timestamp is covered and only the first two windows overlap.

    python 4_model_selection/make_windows.py --window-size 32 [--n-jobs 8]

Output (gitignored): 4_model_selection/data/settings_six/windows_w<w>.npz with
    X              (N, d, w) float32   window values, channels first (the selectors' input layout)
    series_index   (N,) int32          row of the series in `series`
    start          (N,) int32          first timestamp of the window in its series
    series         (S,) str            series names, in split.csv order
Every window inherits the labels and the train/val/test set of its series from
results/settings_six/model_selection/split.csv (run build_labels.py first).
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUTPUT_DIR, SERIES_DIR, windows_path  # noqa: E402


def z_normalise(X):
    """Per-dimension z-normalisation over the series; constant dimensions become 0."""
    mean, std = X.mean(axis=0), X.std(axis=0)
    return np.divide(X - mean, std, out=np.zeros_like(X, dtype=float), where=std > 0)


def window_starts(T, w):
    """Start indices of the windows: 0, then T % w, T % w + w, ... (just 0, w, 2w, ... if w divides T)."""
    if T < w:
        return np.array([], dtype=int)
    r = T % w
    starts = np.arange(r, T - w + 1, w)
    return np.concatenate([[0], starts]) if r else starts


def series_windows(X, w):
    """(n, d, w) windows of a (T, d) series and their start indices."""
    Z = z_normalise(np.asarray(X, dtype=float))
    starts = window_starts(len(Z), w)
    return np.stack([Z[s:s + w].T for s in starts]).astype(np.float32), starts


def read_series(name):
    df = pd.read_csv(os.path.join(SERIES_DIR, name + '.csv'))
    return df.drop(columns=['timestamp', 'is_anomaly']).to_numpy(dtype=float)


def _windows_of(args):
    name, w = args
    return series_windows(read_series(name), w)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--window-size', type=int, required=True)
    p.add_argument('--n-jobs', type=int, default=8)
    args = p.parse_args(argv)
    w = args.window_size

    split = pd.read_csv(os.path.join(OUTPUT_DIR, 'split.csv'))
    names = split.series.tolist()
    t0 = time.time()
    with Pool(args.n_jobs) as pool:
        results = pool.map(_windows_of, [(n, w) for n in names], chunksize=8)
    counts = [len(s) for _, s in results]
    if min(counts) == 0:
        raise ValueError(f'series shorter than w = {w}: {[n for n, c in zip(names, counts) if c == 0][:5]}')

    X = np.concatenate([x for x, _ in results])
    series_index = np.repeat(np.arange(len(names), dtype=np.int32), counts)
    start = np.concatenate([s for _, s in results]).astype(np.int32)
    out = windows_path(w)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out[:-len('.npz')] + '.tmp.npz'
    np.savez(tmp, X=X, series_index=series_index, start=start, series=np.array(names))
    os.replace(tmp, out)

    per_set = split.set.iloc[series_index].value_counts().reindex(['train', 'val', 'test']).to_dict()
    print(f'w = {w}: {len(X)} windows of shape {X.shape[1:]} from {len(names)} series '
          f'({min(counts)}–{max(counts)} per series); windows per set {per_set}')
    print(f'Wrote {os.path.relpath(out)} ({os.path.getsize(out) / 1e6:.0f} MB) in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
