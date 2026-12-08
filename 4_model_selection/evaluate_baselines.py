"""
M2 of MODEL_SELECTION_PLAN.md: baselines that need no selector, evaluated on the val and test series with every
measure (VUS-PR, NDCG@5, aVUSi), by looking up the stored per-series values in metrics.csv.

    python 4_model_selection/evaluate_baselines.py

Baselines (one detector per series unless stated):
    single:<det>        always the same detector
    best_train:<M>      the detector with the highest mean of M over the train series (the "no selector" choice)
    avg_ens             AvgEns of the 10 detectors (its own S and DCM, not a choice among them)
    random              a uniformly random detector; reported as its expectation (mean over the 10 detectors)
    oracle:<M>          the per-series best detector under M (= the label_<M> a selector learns): upper bound for
                        selectors trained on M; its values on the other measures show what optimising M costs there

Outputs (tracked):
    results/settings_six/model_selection/baselines_per_series.csv  series, set, baseline, detector, VUS_PR, NDCG, AVUSI
    results/settings_six/model_selection/baselines_summary.csv      set, baseline, mean and median of each measure
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DETECTORS, LABEL_METRICS, OUTPUT_DIR  # noqa: E402

MEASURES = list(LABEL_METRICS)
EVAL_SETS = ['val', 'test']


def baseline_choices(metrics, split):
    """Long table: series, set, baseline, detector (the chosen detector, '' for avg_ens / random) and the measures."""
    base = metrics[metrics.algorithm.isin(DETECTORS)]
    train = base[base.set == 'train']
    evaluated = base[base.set.isin(EVAL_SETS)]
    frames = []

    def pick(name, chosen):  # chosen: Series series -> detector
        rows = evaluated.merge(chosen.rename('algorithm').reset_index(), on=['series', 'algorithm'])
        frames.append(rows.assign(baseline=name).rename(columns={'algorithm': 'detector'}))

    series = split.set_index('series').loc[lambda s: s.set.isin(EVAL_SETS)].index
    for det in DETECTORS:
        pick(f'single:{det}', pd.Series(det, index=series))
    for m in MEASURES:
        best = train.groupby('algorithm')[m].mean().idxmax()
        pick(f'best_train:{m}', pd.Series(best, index=series))
    for m in MEASURES:
        pick(f'oracle:{m}', split.set_index('series').loc[series, f'label_{m}'])

    avg = metrics[(metrics.algorithm == 'avg_ens') & metrics.set.isin(EVAL_SETS)]
    frames.append(avg.assign(baseline='avg_ens', detector='').drop(columns='algorithm'))
    rand = evaluated.groupby(['series', 'set'], as_index=False)[MEASURES].mean()
    frames.append(rand.assign(baseline='random', detector=''))

    out = pd.concat(frames, ignore_index=True)[['series', 'set', 'baseline', 'detector', *MEASURES]]
    counts = out.groupby(['set', 'baseline']).size()
    expected = split.set.value_counts()
    assert all(counts[(s, b)] == expected[s] for s, b in counts.index), 'a baseline is missing series'
    return out


def summarise(per_series):
    g = per_series.groupby(['set', 'baseline'])[MEASURES]
    summary = g.mean().add_prefix('mean_').join(g.median().add_prefix('median_')).reset_index()
    order = (['oracle:' + m for m in MEASURES] + ['best_train:' + m for m in MEASURES] + ['avg_ens', 'random']
             + ['single:' + d for d in DETECTORS])
    summary['baseline'] = pd.Categorical(summary.baseline, categories=order, ordered=True)
    summary['set'] = pd.Categorical(summary.set, categories=EVAL_SETS, ordered=True)
    return summary.sort_values(['set', 'baseline']).reset_index(drop=True)


def main():
    metrics = pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics.csv'))
    split = pd.read_csv(os.path.join(OUTPUT_DIR, 'split.csv'))
    per_series = baseline_choices(metrics, split)
    summary = summarise(per_series)
    per_series.to_csv(os.path.join(OUTPUT_DIR, 'baselines_per_series.csv'), index=False)
    summary.to_csv(os.path.join(OUTPUT_DIR, 'baselines_summary.csv'), index=False)

    train = metrics[(metrics.set == 'train') & metrics.algorithm.isin(DETECTORS)]
    print('Best detector on train (mean):',
          {m: train.groupby('algorithm')[m].mean().idxmax() for m in MEASURES})
    with pd.option_context('display.width', 200):
        for s in EVAL_SETS:
            t = summary[summary.set == s].set_index('baseline')[[f'mean_{m}' for m in MEASURES]]
            print(f'\n{s} ({(split.set == s).sum()} series), mean of each measure:\n{t.round(3).to_string()}')
    print(f'\nWrote {os.path.relpath(OUTPUT_DIR)}/baselines_per_series.csv ({len(per_series)} rows) '
          f'and baselines_summary.csv')


if __name__ == '__main__':
    main()
