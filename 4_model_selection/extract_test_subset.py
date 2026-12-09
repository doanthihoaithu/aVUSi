"""
Class-balanced subsets of the test series, one per label metric, for evaluating selectors on a test set whose labels are
less dominated by a few detectors (plot_selection_boxplots.py --test-subset: every panel uses the union of the subsets).

For each label metric: the label of a test series is the best of the given detectors (ties -> lower index, as
build_labels.py); every class is capped at --max-ratio times the smallest class, sampled at random (fixed --seed),
without the near-tie filter of extract_train_subset.py. Classes with fewer than --min-class series do not set the cap
(VUS-PR: HBOS is the best of the 5 detectors on 1 test series) but keep all their series. Train and val are untouched.

    python 4_model_selection/extract_test_subset.py                  # d5 detectors, ratio 3, seed 0

Output (tracked): results/settings_six/model_selection/test_subsets/<name>.csv with series, label_metric, label
(one row per series and label metric), and the class counts printed per label metric.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DETECTOR_SUBSETS, DETECTORS, LABEL_METRICS, OUTPUT_DIR, REPO_DIR  # noqa: E402
from extract_train_subset import SHORT, relabel  # noqa: E402

TEST_SUBSETS_DIR = os.path.join(OUTPUT_DIR, 'test_subsets')


def subset_name(subset, max_ratio, seed):
    return f'{subset}_ratio{max_ratio:g}_seed{seed}'


def balanced(labels, max_ratio, min_class, rng):
    """labels: Series series -> label. At most max_ratio x the smallest class (among classes >= min_class) per class."""
    counts = labels.value_counts()
    cap = int(np.floor(max_ratio * counts[counts >= min_class].min()))
    keep = [rng.choice(g.index.to_numpy(), size=min(len(g), cap), replace=False) for _, g in labels.groupby(labels)]
    return labels.loc[sorted(np.concatenate(keep))], cap


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--subset', default='d5', choices=sorted(DETECTOR_SUBSETS) + ['d10'], help='d10: all detectors')
    p.add_argument('--max-ratio', type=float, default=3)
    p.add_argument('--min-class', type=int, default=5, help='classes smaller than this do not set the cap')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args(argv)

    detectors = DETECTORS if args.subset == 'd10' else [d for d in DETECTORS if d in DETECTOR_SUBSETS[args.subset]]
    metrics = pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics.csv'))
    split = pd.read_csv(os.path.join(OUTPUT_DIR, 'split.csv')).set_index('series').set
    test = split[split == 'test'].index
    rng = np.random.default_rng(args.seed)
    rows = []
    for label in LABEL_METRICS:
        table = metrics.pivot(index='series', columns='algorithm', values=label).loc[test]
        labels = relabel(table, detectors, eps=0).set_index('series').label
        kept, cap = balanced(labels, args.max_ratio, args.min_class, rng)
        rows.append(pd.DataFrame({'series': kept.index, 'label_metric': label, 'label': kept.values}))
        counts = kept.value_counts()
        print(f'{label}: {len(labels)} -> {len(kept)} series (cap {cap}); '
              + ', '.join(f'{SHORT[d]} {counts.get(d, 0)}/{(labels == d).sum()}' for d in detectors))
    os.makedirs(TEST_SUBSETS_DIR, exist_ok=True)
    path = os.path.join(TEST_SUBSETS_DIR, subset_name(args.subset, args.max_ratio, args.seed) + '.csv')
    pd.concat(rows, ignore_index=True).to_csv(path, index=False)
    print(f'Wrote {os.path.relpath(path, REPO_DIR)}')


if __name__ == '__main__':
    main()
