"""
Build the AvgEns scores (S, DCM) of Synthetic series from the scores of the 10 base detectors, exactly as the
AvgEns used in the paper (results/settings_six/results.csv):

    S(t)      = mean_j S_j(t)                                   (float32, no rescaling afterwards)
    DCM(t, :) = sum_j [S_j(t) + 1e-5] / sum_j' [S_j'(t) + 1e-5] * DCM_j(t, :)

Checked on 2026-12-08 against the stored paper AvgEns: this reproduces S to float32 rounding and DCM to 1e-16, while
runner_for_avg_ens.py as it stands does not (it uses 3 hard-coded detectors and min-max rescales S).

    python 2_anomaly_detector/build_avg_ens_scores.py --check synthetic_batch_0 synthetic_batch_983   # compare with stored
    python 2_anomaly_detector/build_avg_ens_scores.py --missing                                       # write where absent
    python 2_anomaly_detector/build_avg_ens_scores.py --missing --name avg_ens_d5 \
        --detectors auto_encoder encdec_ad hbos random_black_forest tran_ad          # AvgEns over a subset (AvgEns-5)

Writes <results>/settings_six/merged_results/<name, default avg_ens>/<s>.csv/{anomaly-scores.csv,
docker-algorithm-dimension-contribution.csv}.gz (gzip, like compress_scores.py), never over an existing AvgEns.
With --detectors the same formulas are applied to that subset only (uniform weights over it).
"""
import argparse
import gzip
import io
import os

import numpy as np
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(CURRENT_DIR, 'results', 'settings_six', 'merged_results')
DETECTORS = ['hbos', 'cblof', 'copod', 'random_black_forest', 'auto_encoder', 'denoising_auto_encoder',
             'encdec_ad', 'tran_ad', 'omni_anomaly', 'mtad_gat']
S_FILE, DCM_FILE = 'anomaly-scores.csv', 'docker-algorithm-dimension-contribution.csv'


def _read(path):
    path = path if os.path.exists(path) else path + '.gz'
    return pd.read_csv(path, header=None).values


def _exists(path):
    return os.path.exists(path) or os.path.exists(path + '.gz')


def avg_ens(series, detectors=DETECTORS):
    S = np.stack([_read(os.path.join(RESULTS_DIR, d, series + '.csv', S_FILE)).reshape(-1) for d in detectors], axis=1)
    DCM = np.stack([_read(os.path.join(RESULTS_DIR, d, series + '.csv', DCM_FILE)) for d in detectors], axis=1)
    assert S.shape[0] == DCM.shape[0], series
    weights = np.ones(len(detectors)) / len(detectors)
    new_s = np.average(S, weights=weights, axis=1).astype(np.float32)
    w = S * weights[np.newaxis, :].astype(np.float32) + 1e-5
    new_dcm = np.sum(DCM * (w / w.sum(axis=1, keepdims=True))[:, :, np.newaxis], axis=1)
    return new_s, new_dcm


def _write_gz(array, path):
    buf = io.StringIO()
    pd.DataFrame(array).to_csv(buf, header=False, index=False)
    tmp = path + '.gz.tmp'
    with gzip.open(tmp, 'wt') as f:
        f.write(buf.getvalue())
    os.replace(tmp, path + '.gz')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check', nargs='+', metavar='SERIES', help='compare with the stored AvgEns of these series')
    g.add_argument('--missing', action='store_true', help='write AvgEns for every series that has none')
    p.add_argument('--detectors', nargs='+', choices=DETECTORS, default=DETECTORS,
                   help='base detectors to average (default: all 10, the paper AvgEns)')
    p.add_argument('--name', default='avg_ens', help='output folder under merged_results/ (default: avg_ens)')
    args = p.parse_args()
    if args.name == 'avg_ens' and sorted(args.detectors) != sorted(DETECTORS):
        p.error('a detector subset needs its own --name, avg_ens is the paper AvgEns over all 10 detectors')

    if args.check:
        for s in args.check:
            new_s, new_dcm = avg_ens(s, args.detectors)
            out = os.path.join(RESULTS_DIR, args.name, s + '.csv')
            print(f'{s}: max |S diff| {np.abs(new_s - _read(os.path.join(out, S_FILE)).reshape(-1)).max():.2e}, '
                  f'max |DCM diff| {np.abs(new_dcm - _read(os.path.join(out, DCM_FILE))).max():.2e}')
        return

    series = sorted(s[:-len('.csv')] for s in os.listdir(os.path.join(RESULTS_DIR, DETECTORS[0])) if s.endswith('.csv')
                    and os.path.isdir(os.path.join(RESULTS_DIR, DETECTORS[0], s)))
    todo = [s for s in series if not _exists(os.path.join(RESULTS_DIR, args.name, s + '.csv', S_FILE))]
    print(f'{args.name} over {args.detectors}: {len(series)} series, {len(series) - len(todo)} already done, '
          f'writing {len(todo)}')
    for i, s in enumerate(todo, 1):
        new_s, new_dcm = avg_ens(s, args.detectors)
        out = os.path.join(RESULTS_DIR, args.name, s + '.csv')
        os.makedirs(out, exist_ok=True)
        _write_gz(new_dcm, os.path.join(out, DCM_FILE))
        _write_gz(new_s, os.path.join(out, S_FILE))  # S last: its presence marks a complete series
        if i % 50 == 0 or i == len(todo):
            print(f'[{i}/{len(todo)}] {s}', flush=True)


if __name__ == '__main__':
    main()
