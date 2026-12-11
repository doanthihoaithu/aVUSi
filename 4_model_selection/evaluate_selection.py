"""
M5 of MODEL_SELECTION_PLAN.md: evaluate selectors by the measures of the detector they choose per series (lookup in
metrics.csv), next to the M2 baselines.

    python 4_model_selection/evaluate_selection.py [--set val|test] [--selectors convnet_w32_AVUSI-k5-w10-M50-L64 ...]

Each predictions/<selector>.csv (from train_deep.py) gives two decisions per series:
    vote       the detector most windows predict (ties -> higher mean probability)
    mean_prob  the detector with the highest mean window probability
Outputs (tracked): results/settings_six/model_selection/selection_per_series.csv and selection_summary.csv
(both sets), with the series-level accuracy w.r.t. the selector's own label next to the mean measures.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DETECTORS, MEASURES_ALL, NOSMOOTH_MEASURES, OUTPUT_DIR, SELECTOR_LABELS  # noqa: E402

# incl. the k = 1 and the w = 0 measures (NaN where not computed)
MEASURES = [*MEASURES_ALL, *NOSMOOTH_MEASURES]


def decisions(preds):
    """series -> chosen detector for each decision rule."""
    votes = preds[[f'vote_{d}' for d in DETECTORS]].to_numpy()
    probs = preds[[f'prob_{d}' for d in DETECTORS]].to_numpy()
    vote = np.array([max(range(len(DETECTORS)), key=lambda j: (v[j], p[j])) for v, p in zip(votes, probs)])
    return {'vote': np.array(DETECTORS)[vote], 'mean_prob': np.array(DETECTORS)[probs.argmax(1)]}


def label_metric_of(selector):
    for m in sorted(SELECTOR_LABELS, key=len, reverse=True):
        if selector.endswith('_' + m):
            return m
    raise ValueError(f'cannot tell the label metric of {selector}')


def evaluate(selector, preds, metrics, split):
    label = label_metric_of(selector)
    truth = split.set_index('series')[f'label_{label}']
    lookup = metrics[metrics.algorithm.isin(DETECTORS)].set_index(['series', 'algorithm']).reindex(columns=MEASURES)
    frames = []
    for rule, chosen in decisions(preds).items():
        df = preds[['series', 'set']].assign(selector=selector, label_metric=label, decision=rule, detector=chosen)
        df = df.join(lookup, on=['series', 'detector'])
        df['correct'] = df.detector.to_numpy() == truth.loc[df.series].to_numpy()
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def summarise(per_series, split):
    rows = []
    for (sel, label, rule, s), g in per_series.groupby(['selector', 'label_metric', 'decision', 'set']):
        truth = split.set_index('series').loc[g.series, f'label_{label}']
        row = dict(set=s, selector=sel, label_metric=label, decision=rule, n=len(g), accuracy=g.correct.mean(),
                   balanced_accuracy=balanced_accuracy_score(truth, g.detector),
                   chosen=g.detector.value_counts().head(3).to_dict())
        row.update({f'mean_{m}': g[m].mean() for m in MEASURES})
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--set', choices=['val', 'test'], default='val', help='set to print (both are written)')
    p.add_argument('--selectors', nargs='+', help='default: every file in predictions/')
    args = p.parse_args(argv)

    metrics = pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics.csv'))
    split = pd.read_csv(os.path.join(OUTPUT_DIR, 'split.csv'))
    files = sorted(glob.glob(os.path.join(OUTPUT_DIR, 'predictions', '*.csv')))
    names = [os.path.basename(f)[:-4] for f in files]
    if args.selectors:
        files = [f for f, n in zip(files, names) if n in args.selectors]
    per_series = []
    for f in files:
        preds = pd.read_csv(f)
        preds = preds[preds.set.isin(['val', 'test'])]
        per_series.append(evaluate(os.path.basename(f)[:-4], preds, metrics, split))
    per_series = pd.concat(per_series, ignore_index=True)
    summary = summarise(per_series, split)
    per_series.to_csv(os.path.join(OUTPUT_DIR, 'selection_per_series.csv'), index=False)
    summary.to_csv(os.path.join(OUTPUT_DIR, 'selection_summary.csv'), index=False)

    base = pd.read_csv(os.path.join(OUTPUT_DIR, 'baselines_summary.csv'))
    base = base[(base.set == args.set) & ~base.baseline.str.startswith('single:')].set_index('baseline')
    show = summary[summary.set == args.set].set_index(['selector', 'decision'])
    cols = [f'mean_{m}' for m in MEASURES]
    with pd.option_context('display.width', 250, 'display.max_colwidth', 80):
        print(f'{args.set}: selectors\n{show[["accuracy", "balanced_accuracy", *cols, "chosen"]].round(3).to_string()}')
        print(f'\n{args.set}: baselines\n{base.reindex(columns=cols).round(3).to_string()}')


if __name__ == '__main__':
    main()
