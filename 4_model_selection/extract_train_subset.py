"""
Extract a training subset for a selector with fewer classes and less class imbalance:
  - only the given base detectors are candidate classes (labels are re-derived as the argmax among them);
  - series whose best and second-best detector (among those) differ by less than --eps are dropped (near-ties);
  - optionally, each class is undersampled to at most --max-ratio times the smallest class, or to at most --cap
    series (only the dominant classes are cut), keeping the series with the clearest label (largest margin) first.
Only the train split (split.csv) is used by default; --sets train val pools the val series in as well (the selector is
then trained without a val set: train_deep.py keeps the last epoch). Test is never touched.

    python 4_model_selection/extract_train_subset.py                                  # 5 detectors below, eps 0.01
    python 4_model_selection/extract_train_subset.py --max-ratio 3
    python 4_model_selection/extract_train_subset.py --detectors auto_encoder random_black_forest tran_ad
    python 4_model_selection/extract_train_subset.py --all-detectors --eps 0 --cap 60 --sets train val    # d10, no val
    python 4_model_selection/extract_train_subset.py --all-detectors --eps 0 --cap 60 --sets train val --union
        # the same series for every label (union of the per-label selections), so selectors differ only by label

Default detectors (AE, EncDec, HBOS, RBF, TranAD): of all 252 sets of 5, the one that keeps the most of the oracle
headroom (97% on average over the three labels; analysis of 2026-12-09). Sets of 5 with a smallest class above
~20 series all leave out AE/RBF/TranAD and select worse than always picking TranAD.

Outputs, one folder per label metric:
  results/settings_six/model_selection/train_subsets/<name>/<LABEL>/labels.csv   (tracked) series, label, label_id,
      margin and the label metric of every candidate detector
  results/settings_six/model_selection/train_subsets/<name>/summary.csv          class counts per label
  4_model_selection/data/settings_six/train_subsets/<name>/<LABEL>/series/       (gitignored) hard links (copies if
      linking fails) of each series' <s>.csv and <s>.labels.csv
"""
import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DETECTORS, OUTPUT_DIR, SELECTOR_LABELS, SERIES_DIR, WINDOWS_DIR, with_derived_labels  # noqa: E402

SHORT = {'hbos': 'HBOS', 'denoising_auto_encoder': 'DAE', 'cblof': 'CBLOF', 'random_black_forest': 'RBF',
         'auto_encoder': 'AE', 'tran_ad': 'TranAD', 'omni_anomaly': 'Omni', 'mtad_gat': 'MTAD-GAT', 'copod': 'COPOD',
         'encdec_ad': 'EncDec'}
DEFAULT_DETECTORS = ['auto_encoder', 'encdec_ad', 'hbos', 'random_black_forest', 'tran_ad']


def relabel(table, detectors, eps):
    """table: series x detectors (one label metric). Returns series, label, margin, kept (margin >= eps)."""
    values = table[detectors].to_numpy()
    order = np.sort(values, axis=1)
    out = pd.DataFrame({'series': table.index,
                        'label': [detectors[i] for i in values.argmax(axis=1)],
                        'margin': order[:, -1] - order[:, -2]})
    out['kept'] = out.margin >= eps
    return out


def undersample(labels, max_ratio=None, cap=None):
    """At most cap series per class, or max_ratio x the smallest class, largest margins first."""
    if cap is None:
        cap = int(np.floor(max_ratio * labels.label.value_counts().min()))
    return (labels.sort_values('margin', ascending=False).groupby('label', group_keys=False).head(cap)
            .sort_values('series'))


def link_series(series, dest):
    os.makedirs(dest, exist_ok=True)
    for s in series:
        for suffix in ('.csv', '.labels.csv'):
            src, dst = os.path.join(SERIES_DIR, s + suffix), os.path.join(dest, s + suffix)
            if os.path.exists(dst):
                continue
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--detectors', nargs='+', choices=DETECTORS, default=DEFAULT_DETECTORS)
    p.add_argument('--all-detectors', action='store_true', help='all 10 base detectors (overrides --detectors)')
    p.add_argument('--eps', type=float, default=0.01, help='drop series whose best-minus-second margin is below this')
    p.add_argument('--max-ratio', type=float, help='undersample every class to at most this times the smallest')
    p.add_argument('--cap', type=int, help='undersample every class to at most this many series (the dominant classes)')
    p.add_argument('--union', action='store_true',
                   help='train every label on the same series: the union of the per-label selections')
    p.add_argument('--sets', nargs='+', default=['train'], choices=['train', 'val'])
    p.add_argument('--no-series', action='store_true', help='write the label files only, no series links')
    args = p.parse_args(argv)

    if args.max_ratio and args.cap:
        p.error('give --max-ratio or --cap, not both')
    detectors = DETECTORS if args.all_detectors else [d for d in DETECTORS if d in args.detectors]
    name = (f'd{len(detectors)}_{"all" if args.all_detectors else "-".join(SHORT[d] for d in detectors)}'
            f'_eps{args.eps:g}' + (f'_ratio{args.max_ratio:g}' if args.max_ratio else '')
            + (f'_cap{args.cap}' if args.cap else '') + ('_union' if args.union else '') + ('' if args.sets == ['train'] else '_' + '-'.join(args.sets)))
    metrics = with_derived_labels(pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics.csv')))  # + AddC
    split = pd.read_csv(os.path.join(OUTPUT_DIR, 'split.csv')).set_index('series').set
    pool = split[split.isin(args.sets)].index

    def selected(label):
        table = metrics.pivot(index='series', columns='algorithm', values=label).loc[pool]
        labels = relabel(table, detectors, args.eps)
        kept = labels[labels.kept].drop(columns='kept')
        if args.max_ratio or args.cap:
            kept = undersample(kept, args.max_ratio, args.cap)
        return table, labels, kept

    common = None
    if args.union:  # one series set for every label: the union of the per-label selections
        common = set().union(*(selected(label)[2].series for label in SELECTOR_LABELS))
    summary = []
    for label in SELECTOR_LABELS:
        table, labels, kept = selected(label)
        all_counts = labels.label.value_counts()
        if common is not None:
            kept = labels[labels.series.isin(common)].drop(columns='kept')
        kept['label_id'] = kept.label.map({d: i for i, d in enumerate(detectors)})
        kept = kept.merge(table[detectors].add_prefix(f'{label}_'), left_on='series', right_index=True)
        out_dir = os.path.join(OUTPUT_DIR, 'train_subsets', name, label)
        os.makedirs(out_dir, exist_ok=True)
        kept[['series', 'label', 'label_id', 'margin', *[f'{label}_{d}' for d in detectors]]].to_csv(
            os.path.join(out_dir, 'labels.csv'), index=False)
        if not args.no_series:
            link_series(kept.series, os.path.join(WINDOWS_DIR, 'train_subsets', name, label, 'series'))
        counts = kept.label.value_counts()
        for d in detectors:
            summary.append(dict(label_metric=label, detector=SHORT[d], before=int(all_counts.get(d, 0)),
                                after=int(counts.get(d, 0))))
        print(f'{label}: {len(labels)} series -> {len(kept)} '
              f'({(~labels.kept).sum()} near-ties dropped'
              + (f', undersampled to {args.max_ratio:g}x the smallest class' if args.max_ratio else '')
              + (f', classes capped at {args.cap} series' if args.cap else '')
              + (', union over the labels' if args.union else '') + '); '
              + ', '.join(f'{SHORT[d]} {counts.get(d, 0)}' for d in detectors)
              + f'; largest/smallest {counts.max() / max(counts.min(), 1):.1f}')
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(OUTPUT_DIR, 'train_subsets', name, 'summary.csv'), index=False)
    print(f'Wrote {os.path.relpath(os.path.join(OUTPUT_DIR, "train_subsets", name))}/'
          + ('' if args.no_series else
             f' and series links in {os.path.relpath(os.path.join(WINDOWS_DIR, "train_subsets", name))}/'))


if __name__ == '__main__':
    main()
