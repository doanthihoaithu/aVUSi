"""Convert the SHAD benchmark (github.com/scality/shad) into detector-ready CSVs for 2_anomaly_detector.

SHAD: 215 series of 171 dimensions (1-minute telemetry of a Scality RING cluster) with a top-level label and a
per-dimension label. Paper protocol: the 83 nominal series are the training set, the 132 anomalous series the test set.

Input : a checkout of the SHAD repository (Dataset/<scenario>/<id>.csv), e.g.
        git clone --depth 1 --filter=blob:none --sparse https://github.com/scality/shad.git 2_anomaly_detector/data/raw/shad
        git -C 2_anomaly_detector/data/raw/shad sparse-checkout set Dataset Annotations
Output: 2_anomaly_detector/data/mts/shad/semisupervised/
        nominal_<id>.csv                   training series (timestamp, Dim1..Dim171, is_anomaly = 0)
        <id>.csv, <id>.labels.csv          test series and their (T, 171) dimension-wise labels
        datasets_merged.json               {"shad": {"train_paths": [...], "test_paths": [...]}}
        series_information.csv             scenario, length, anomaly ratio and anomalous dimensions per test series
        dimensions.csv                     Dim<i> -> SHAD metric name

Preprocessing: dimension names are harmonised (s0-/s1-/s2- -> store1-/store2-/store3-, as the SHAD loader does) and
ordered as in the first file; missing values (< 2 %) are forward-filled, then back-filled, then set to 0.

Usage: python process_shad_for_running_mts_detectors.py [--src DIR] [--out DIR]
"""
import argparse
import glob
import json
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SRC = os.path.join(ROOT, '2_anomaly_detector', 'data', 'raw', 'shad')
DEFAULT_OUT = os.path.join(ROOT, '2_anomaly_detector', 'data', 'mts', 'shad', 'semisupervised')


def harmonise(column):
    return re.sub(r'^(label_)?s([012])-', lambda m: (m.group(1) or '') + f'store{int(m.group(2)) + 1}-', column)


def load(path, metrics=None):
    df = pd.read_csv(path)
    df.columns = [harmonise(c) for c in df.columns]
    if metrics is None:
        metrics = [c for c in df.columns if c != 'metric_timestamp' and not c.startswith('label')]
    X = df[metrics].ffill().bfill().fillna(0.0).to_numpy()
    DL = df[['label_' + m for m in metrics]].to_numpy().astype(int)
    L = df['label'].to_numpy().astype(int)
    assert (DL.max(axis=1) == L).all(), f'{path}: label is not the OR of the dimension-wise labels'
    return X, L, DL, metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default=DEFAULT_SRC)
    ap.add_argument('--out', default=DEFAULT_OUT)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.src, 'Dataset', '*', '*.csv')))
    assert len(files) == 215, f'expected 215 SHAD series under {args.src}/Dataset, found {len(files)}'
    os.makedirs(args.out, exist_ok=True)

    metrics, train, test, info = None, [], [], []
    for path in files:
        scenario, sid = os.path.basename(os.path.dirname(path)), os.path.splitext(os.path.basename(path))[0]
        X, L, DL, metrics = load(path, metrics)
        dims = [f'Dim{i + 1}' for i in range(X.shape[1])]
        df = pd.DataFrame(X, columns=dims)
        df.insert(0, 'timestamp', range(len(df)))
        df['is_anomaly'] = L
        if scenario == 'Nominal':
            name = f'nominal_{sid}.csv'
            train.append(f'./{name}')
        else:
            name = f'{sid}.csv'
            test.append(f'./{name}')
            pd.DataFrame(DL, columns=dims).to_csv(os.path.join(args.out, f'{sid}.labels.csv'))
            info.append(dict(test_batch_id=f'{sid}.out', scenario=scenario, length=len(L), anomaly_ratio=L.mean(),
                             anomalous_dims=int(DL.any(axis=0).sum())))
        df.to_csv(os.path.join(args.out, name), index=False)

    with open(os.path.join(args.out, 'datasets_merged.json'), 'w') as f:
        json.dump({'shad': {'train_paths': train, 'test_paths': test, 'type': 'real test'}}, f, indent=4)
    pd.DataFrame(info).to_csv(os.path.join(args.out, 'series_information.csv'), index=False)
    pd.DataFrame({'dimension': [f'Dim{i + 1}' for i in range(len(metrics))], 'metric': metrics}).to_csv(
        os.path.join(args.out, 'dimensions.csv'), index=False)
    print(f'{len(train)} training and {len(test)} test series, {len(metrics)} dimensions -> {args.out}')


if __name__ == '__main__':
    main()
