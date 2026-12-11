"""
M1 of MODEL_SELECTION_PLAN.md: per-series selector labels and the one fixed split.

    python 4_model_selection/build_labels.py [--val-fraction 0.2] [--seed 42]

Inputs: the per-series measures recomputed by 3_metric_calculator/recompute_metrics.py
    2_anomaly_detector/results/settings_six/recomputed/default/results.csv            973 paper batches
    2_anomaly_detector/results/settings_six/recomputed/default-non-paper/results.csv  417 other batches
Outputs (tracked, small):
    results/settings_six/model_selection/metrics.csv  series, set, algorithm, VUS_PR-L64, NDCG-k5-w10, AVUSI-k5-w10-M50-L64,
                                                      NDCG-k1-w10, AVUSI-k1-w10-M50-L64 (names of common.py; 11 algorithms incl.
                                                      AvgEns), the lookup table for evaluating selections
    results/settings_six/model_selection/split.csv    series, set (train | val | test), label_<metric> (detector name)
                                                      and label_<metric>_id (class index in common.DETECTORS), for the
                                                      three measures and the derived AddC / HarC (arithmetic / harmonic mean of VUS-PR and NDCG)

Label of a series under a metric = the base detector with the highest value (AvgEns is not a class); ties go to the
detector listed first in common.DETECTORS. Split: the 417 non-paper batches are the test set; the 973 paper batches
are split into train / val by series, stratified on the aVUSi label, with a fixed seed. One split for all metrics.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DETECTORS, EXTRA_MEASURES, EXTRA_NON_PAPER_METRICS, EXTRA_PAPER_METRICS,  # noqa: E402
                    LABEL_METRICS, NON_PAPER_METRICS, NOSMOOTH_LABELS, OUTPUT_DIR, PAPER_METRICS, SELECTOR_LABELS,
                    W0_NON_PAPER_METRICS, W0_PAPER_METRICS, with_derived_labels)

EXTRA_SOURCES = (EXTRA_PAPER_METRICS, EXTRA_NON_PAPER_METRICS, W0_PAPER_METRICS, W0_NON_PAPER_METRICS)

STRATIFY_METRIC = 'AVUSI-k5-w10-M50-L64'


def load_metrics(paper_path=PAPER_METRICS, non_paper_path=NON_PAPER_METRICS):
    """Long table: series, set (paper | test), algorithm, one column per label metric."""
    frames = []
    for path, subset in ((paper_path, 'paper'), (non_paper_path, 'test')):
        df = pd.read_csv(path)
        df = df[['test_batch_id', 'algorithm', *LABEL_METRICS]]
        df.insert(0, 'series', df.pop('test_batch_id').str.replace(r'\.out$', '', regex=True))
        df.insert(1, 'set', subset)
        frames.append(df)
    metrics = pd.concat(frames, ignore_index=True)
    # the k = 1 measures (common.EXTRA_MEASURES) and the w = 0 labels (common.NOSMOOTH_LABELS): each column from the
    # first of EXTRA_SOURCES that has a value; NaN where no file has one
    wanted = [*EXTRA_MEASURES, *NOSMOOTH_LABELS]
    extra = []
    for path in EXTRA_SOURCES:
        if not os.path.exists(path):
            print(f'No {os.path.relpath(path)}: its columns are left empty for those series')
            continue
        df = pd.read_csv(path, usecols=lambda c: c in ('test_batch_id', 'algorithm', *wanted))
        df.insert(0, 'series', df.pop('test_batch_id').str.replace(r'\.out$', '', regex=True))
        extra.append(df)
    if extra:
        extra = pd.concat(extra, ignore_index=True).groupby(['series', 'algorithm'], sort=False).first().reset_index()
        metrics = metrics.merge(extra.reindex(columns=['series', 'algorithm', *wanted]), on=['series', 'algorithm'],
                                how='left')
    else:
        metrics = metrics.assign(**{m: np.nan for m in wanted})
    dup = metrics.duplicated(['series', 'algorithm'])
    if dup.any():
        raise ValueError(f'{dup.sum()} duplicated (series, algorithm) rows, e.g. {metrics[dup].iloc[0].tolist()}')
    overlap = set(metrics.loc[metrics.set == 'paper', 'series']) & set(metrics.loc[metrics.set == 'test', 'series'])
    if overlap:
        raise ValueError(f'{len(overlap)} series in both the paper and the test set, e.g. {sorted(overlap)[:3]}')
    return metrics


def make_labels(metrics, detectors=DETECTORS):
    """One row per series: the argmax detector per metric (ties -> first in `detectors`, NaN ignored), the number of
    tied detectors, and whether a detector score was missing. Series with no value for a metric get no label."""
    rows = []
    metrics = with_derived_labels(metrics)  # labels also for AddC and HarC
    for series, group in metrics[metrics.algorithm.isin(detectors)].groupby('series', sort=True):
        row = {'series': series, 'set': group['set'].iloc[0]}
        for metric in [m for m in SELECTOR_LABELS if m in metrics.columns]:  # the k = 1 measures may be absent
            values = group.set_index('algorithm')[metric].reindex(detectors).to_numpy(dtype=float)
            row[f'n_missing_{metric}'] = int(np.isnan(values).sum())
            if np.isnan(values).all():
                row[f'label_{metric}_id'], row[f'label_{metric}'], row[f'n_tied_{metric}'] = -1, '', 0
                continue
            best = np.nanmax(values)
            idx = int(np.flatnonzero(values == best)[0])  # first detector at the maximum
            row[f'label_{metric}_id'], row[f'label_{metric}'] = idx, detectors[idx]
            row[f'n_tied_{metric}'] = int((values == best).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def split_paper_series(labels, val_fraction, seed, stratify_metric=STRATIFY_METRIC):
    """Assign train / val to the paper series, stratified on one label; classes too small to stratify (< 2 series)
    are pooled into one stratum, itself merged into the largest class if it is still smaller than 2."""
    paper = labels[labels.set == 'paper']
    strata = paper[f'label_{stratify_metric}_id']
    counts = strata.value_counts()
    small = counts[counts < 2].index
    pooled = -2 if counts[small].sum() >= 2 else counts.idxmax()
    strata = strata.where(~strata.isin(small), pooled)
    train, val = train_test_split(paper.series, test_size=val_fraction, random_state=seed, stratify=strata)
    out = labels.copy()
    out.loc[out.series.isin(train), 'set'] = 'train'
    out.loc[out.series.isin(val), 'set'] = 'val'
    return out


def _series_number(name):
    return int(name.rsplit('_', 1)[-1])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--val-fraction', type=float, default=0.2, help='share of the paper series used for validation')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output-dir', default=OUTPUT_DIR)
    args = p.parse_args(argv)

    metrics = load_metrics()
    labels = make_labels(metrics)
    unlabeled = labels[[f'label_{m}_id' for m in LABEL_METRICS]].lt(0).any(axis=1)
    if unlabeled.any():
        print(f'Dropping {unlabeled.sum()} series without a value for some metric: {labels.series[unlabeled].tolist()[:5]}')
        labels = labels[~unlabeled]
    split = split_paper_series(labels, args.val_fraction, args.seed)
    split = split.sort_values('series', key=lambda s: s.map(_series_number)).reset_index(drop=True)

    set_of = split.set_index('series')['set']
    metrics = metrics[metrics.series.isin(set_of.index)].copy()
    metrics['set'] = metrics.series.map(set_of)
    metrics = metrics.sort_values(['series', 'algorithm'], key=lambda s: s.map(_series_number) if s.name == 'series'
                                  else s).reset_index(drop=True)

    os.makedirs(args.output_dir, exist_ok=True)
    columns = ['series', 'set'] + [c for m in SELECTOR_LABELS if f'label_{m}' in split
                                   for c in (f'label_{m}', f'label_{m}_id', f'n_tied_{m}')]
    split[columns].to_csv(os.path.join(args.output_dir, 'split.csv'), index=False)
    metrics.to_csv(os.path.join(args.output_dir, 'metrics.csv'), index=False)

    print(f'Series per set: {split.set.value_counts().reindex(["train", "val", "test"]).to_dict()} '
          f'(seed {args.seed}, val fraction {args.val_fraction}, stratified on label_{STRATIFY_METRIC})')
    missing = {m: int(split.get(f'n_missing_{m}', pd.Series(dtype=int)).sum()) for m in LABEL_METRICS}
    print(f'Missing detector values per metric: {missing}')
    for metric in [m for m in SELECTOR_LABELS if f'label_{m}' in split]:
        table = pd.crosstab(split[f'label_{metric}'], split.set).reindex(columns=['train', 'val', 'test'],
                                                                         index=DETECTORS, fill_value=0)
        ties = int((split[f'n_tied_{metric}'] > 1).sum())
        print(f'\nlabel_{metric} ({ties} series with a tie):\n{table.to_string()}')
    acc, interp, joint = (f'label_{m}' for m in LABEL_METRICS)
    print(f'\nSame label under {acc[6:]} and {joint[6:]}: {(split[acc] == split[joint]).mean():.1%} of the series; '
          f'{interp[6:]} and {joint[6:]}: {(split[interp] == split[joint]).mean():.1%}')
    print(f'Wrote {os.path.relpath(args.output_dir)}/split.csv ({len(split)} series) and metrics.csv ({len(metrics)} rows)')


if __name__ == '__main__':
    main()
