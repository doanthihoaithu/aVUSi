"""
M6 of MODEL_SELECTION_PLAN.md: combine the top-k detectors a selector ranks highest for a series, and recompute
VUS-PR, NDCG@5 and aVUSi@5 on the combined S and DCM (defaults L = 64, k = 5, w = 10, M = 50), and NDCG@1 / aVUSi@1 (k = 1).
A file written before the k = 1 measures existed gets only those two added (same stored weights).
--no-smoothing adds NDCG@k and aVUSi@k without DCM smoothing (w = 0; k = 5 and k = 1): NDCG-k5-w0,
AVUSI-k5-w0-M50-L64, NDCG-k1-w0, AVUSI-k1-w0-M50-L64 (common.NOSMOOTH_MEASURES), the same way to the existing files.
Measure names carry their parameters (common.py); every measure is computed from its name.

Weights per series (from predictions/<selector>.csv): `average` = mean window probability, `vote` = share of
windows; everything outside the top k is dropped and the rest renormalised (3-MSAD utils.compute_weighted_scores).
Combination = the paper's AvgEns construction (2_anomaly_detector/build_avg_ens_scores.py) with those weights over
the k detectors:
    S(t)      = sum_j w_j S_j(t)
    DCM(t, :) = sum_j [w_j S_j(t) + 1e-5] / sum_j' [w_j' S_j'(t) + 1e-5] * DCM_j(t, :)
so k = 1 gives back the chosen detector and uniform weights over the 10 detectors give back AvgEns (--self-check).

    python 4_model_selection/evaluate_combination.py --self-check
    python 4_model_selection/evaluate_combination.py --set val  --selectors convnet_w32_sqrtw-lr1e-3_AVUSI-k5-w10-M50-L64 ...
    python 4_model_selection/evaluate_combination.py --set test --from-val      # best (weighting, k) per selector on val
    python 4_model_selection/evaluate_combination.py --set val --selectors static_AVUSI-k5-w10-M50-L64 --weightings average
                                     # baseline: uniform mix of the k detectors with the best train mean of aVUSi@5
    python 4_model_selection/evaluate_combination.py --set test --selectors avgens_d5 --weightings average --k 5
                                     # baseline: AvgEns over the d5 subset of common.DETECTOR_SUBSETS (AvgEns-5)
                                     # (avgens_d10 --k 10: AvgEns over all 10 detectors)
    python 4_model_selection/evaluate_combination.py --set test --no-smoothing 5 --weightings average --k 3 \
        --selectors convnet_w32_noval-sqrtw-lr1e-3_AVUSI-k5-w10-M50-L64 ...   # add the w = 0 measures

Outputs (tracked): results/settings_six/model_selection/combination/<set>/<selector>__<weighting>_k<k>.csv (one row per
series; existing files are skipped) and combination_summary.csv (every file, both sets).
One process; uses the GPU when available (several GPU workers gave wrong values, see recompute_metrics.py --gpu).
"""
import argparse
import contextlib
import glob
import io
import os
import sys
import time

import numpy as np
import pandas as pd

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODULE_DIR)
from common import (DETECTOR_SUBSETS, DETECTORS, MEASURES_ALL, NOSMOOTH_MEASURES, OUTPUT_DIR, REPO_DIR,  # noqa: E402
                    SERIES_DIR, label_of, parse_name,
                    SET_MEMBERS, with_derived_labels)

# 3_metric_calculator first: both folders have a utils.py, and metrics/ needs the 3_metric_calculator one.
sys.path.insert(0, os.path.join(REPO_DIR, '2_anomaly_detector'))
sys.path.insert(0, os.path.join(REPO_DIR, '3_metric_calculator'))
import build_avg_ens_scores as avg  # noqa: E402
import recompute_metrics as rm  # noqa: E402

MEASURES = MEASURES_ALL
COMB_DIR = os.path.join(OUTPUT_DIR, 'combination')
DEFAULT_K = [2, 3]
DEFAULT_WEIGHTINGS = ['average', 'vote']


def topk_weights(values, k):
    """Keep the k largest (ties -> lower index), renormalise; all-zero rows fall back to the single top entry."""
    values = np.asarray(values, dtype=float)
    keep = np.argsort(-values, kind='stable')[:k]
    w = np.zeros_like(values)
    w[keep] = values[keep]
    if w.sum() <= 0:
        w[keep[0]] = 1.0
    return w / w.sum()


def combine(S, DCM, weights):
    """S (T, n), DCM (T, n, d), weights (n,) -> combined S (T,) and DCM (T, d); zero-weight detectors are left out."""
    used = np.flatnonzero(weights > 0)
    S, DCM, w = S[:, used], DCM[:, used], weights[used]
    new_s = np.average(S, weights=w, axis=1).astype(np.float32)
    contrib = S * w[np.newaxis, :].astype(np.float32) + 1e-5
    new_dcm = np.sum(DCM * (contrib / contrib.sum(axis=1, keepdims=True))[:, :, np.newaxis], axis=1)
    return new_s, new_dcm


class Scorer:
    """Any measure named as in common.py (parameters in the name), computed as recompute_metrics.compute_one does;
    L and M must be those of conf/config.yaml (the VUS settings are not passed per measure)."""

    def __init__(self):
        from omegaconf import OmegaConf
        path = os.path.join(REPO_DIR, 'conf', 'config.yaml')
        cfg = OmegaConf.load(path if os.path.exists(path) else path + '.example')
        self.cfg = cfg.parameter_sensitivity_analysis.datasets.settings_six
        (self.k, self.w), = rm.default_grid(self.cfg)[0]
        self.m = self.cfg.default_selected_n_interpretability_sensitivity_levels
        self.metric_cfg = {'vus_slope': self.cfg.vus_slope, 'vus_n_thresholds': self.cfg.vus_n_thresholds}
        from metrics.ffvus.ffvus_metrics import FFVUS
        from metrics.interpretability_metrics import AVUSI, IndependentNDCG
        self.FFVUS, self.AVUSI, self.NDCG = FFVUS, AVUSI, IndependentNDCG

    def _ndcg(self, k, S, DL, DCM, w=None):
        w = self.w if w is None else w
        return float(self.NDCG(**rm._metric_kwargs(self.metric_cfg, k, w)).score_for_different_k(S, DL, DCM)[
            (k, w)]['value'])

    def _avusi(self, k, L, S, DL, DCM, w=None):
        w = self.w if w is None else w
        with contextlib.redirect_stdout(io.StringIO()):
            res = self.AVUSI(**rm._metric_kwargs(self.metric_cfg, k, w, self.m)).score_for_different_k(L, S, DL, DCM)
        return float(res[(k, w, self.m)]['value'])

    def __call__(self, L, DL, S, DCM, measures=MEASURES):
        def compute(name):
            kind, p = parse_name(name)
            if 'L' in p:
                assert p['L'] == self.metric_cfg['vus_slope'], f'{name}: L differs from vus_slope of the config'
            if kind == 'VUS_PR':
                return float(self.FFVUS(slope=self.metric_cfg['vus_slope']).score(L, S)['value'])
            if kind == 'NDCG':
                return self._ndcg(p['k'], S, DL, DCM, w=p['w'])
            assert kind == 'AVUSI' and p['M'] == self.m, name
            return self._avusi(p['k'], L, S, DL, DCM, w=p['w'])

        return {m: compute(m) for m in measures}


def load_series(series):
    x_path, dl_path = rm.series_files(os.path.dirname(SERIES_DIR), series)
    L = pd.read_csv(x_path).iloc[:, -1].values
    DL = pd.read_csv(dl_path, index_col=0).values
    S = np.stack([avg._read(os.path.join(avg.RESULTS_DIR, d, series + '.csv', avg.S_FILE)).reshape(-1)
                  for d in DETECTORS], axis=1)
    DCM = np.stack([avg._read(os.path.join(avg.RESULTS_DIR, d, series + '.csv', avg.DCM_FILE)) for d in DETECTORS],
                   axis=1)
    return L, DL, S, DCM


def static_weights(metric):
    """Baseline without a selector ('static_<metric>'): the same detectors for every series, ranked by their mean
    <metric> on the train series; values 1 + 1e-6 * mean, so the top k get (almost exactly) uniform weights."""
    metrics = pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics.csv'))
    split = pd.read_csv(os.path.join(OUTPUT_DIR, 'split.csv')).set_index('series')
    train_mean = metrics[(metrics.set == 'train') & metrics.algorithm.isin(DETECTORS)].groupby('algorithm')[metric].mean()
    values = 1 + 1e-6 * train_mean.reindex(DETECTORS).to_numpy()
    return pd.DataFrame([values] * len(split), index=split.index, columns=DETECTORS), split['set']


def subset_weights(subset):
    """Baseline without a selector ('avgens_<subset>'): uniform weights over a named detector subset (common.py), i.e.
    AvgEns restricted to it; run with k = the subset size. Same S/DCM as build_avg_ens_scores.py --detectors."""
    detectors = DETECTORS if subset == f'd{len(DETECTORS)}' else DETECTOR_SUBSETS[subset]
    split = pd.read_csv(os.path.join(OUTPUT_DIR, 'split.csv')).set_index('series')
    values = np.array([1.0 if d in detectors else 0.0 for d in DETECTORS])
    return pd.DataFrame([values] * len(split), index=split.index, columns=DETECTORS), split['set']


def selector_weights(selector, weighting):
    if selector.startswith('static_'):
        return static_weights(selector[len('static_'):])
    if selector.startswith('avgens_'):
        return subset_weights(selector[len('avgens_'):])
    preds = pd.read_csv(os.path.join(OUTPUT_DIR, 'predictions', selector + '.csv')).set_index('series')
    prefix = 'prob_' if weighting == 'average' else 'vote_'
    return preds[[prefix + d for d in DETECTORS]].set_axis(DETECTORS, axis=1), preds['set']


def config_path(eval_set, selector, weighting, k):
    return os.path.join(COMB_DIR, eval_set, f'{selector}__{weighting}_k{k}.csv')


def missing_measures(path, measures=MEASURES):
    """Measures absent from an existing configuration file (written before the k = 1 measures existed)."""
    return [m for m in measures if m not in pd.read_csv(path, nrows=1).columns]


def add_measures(eval_set, configs, scorer, measures=MEASURES):
    """Add the missing measures to existing files, from their stored weights (the other columns are kept)."""
    todo = {c: missing_measures(config_path(eval_set, *c), measures) for c in configs if os.path.exists(config_path(eval_set, *c))}
    todo = {c: m for c, m in todo.items() if m}
    if not todo:
        return
    print(f'{eval_set}: adding {sorted(set(sum(todo.values(), [])))} to {len(todo)} existing configurations')
    frames = {c: pd.read_csv(config_path(eval_set, *c)) for c in todo}
    series = sorted(set.intersection(*[set(f.series) for f in frames.values()]))
    new = {c: {} for c in todo}
    t0 = time.time()
    for i, s in enumerate(series, 1):
        L, DL, S, DCM = load_series(s)
        for c, measures in todo.items():
            row = frames[c].set_index('series').loc[s]
            new_s, new_dcm = combine(S, DCM, row[[f'w_{d}' for d in DETECTORS]].to_numpy(dtype=float))
            new[c][s] = scorer(L, DL, new_s, new_dcm, measures)
        if i % 20 == 0 or i == len(series):
            print(f'  [{i}/{len(series)}] {s} | {time.time() - t0:.0f}s', flush=True)
    for c, f in frames.items():
        f = f.join(pd.DataFrame.from_dict(new[c], orient='index'), on='series')
        path = config_path(eval_set, *c)
        f.to_csv(path + '.tmp', index=False)
        os.replace(path + '.tmp', path)


def run(eval_set, configs, scorer, measures=MEASURES):
    """configs: list of (selector, weighting, k). Loads each series once and scores every missing config on it."""
    add_measures(eval_set, configs, scorer, measures)
    todo = [c for c in configs if not os.path.exists(config_path(eval_set, *c))]
    print(f'{eval_set}: {len(configs)} configurations, {len(configs) - len(todo)} done, {len(todo)} to compute')
    if not todo:
        return
    weights = {}
    for sel, wt, _ in todo:
        if (sel, wt) not in weights:
            weights[(sel, wt)] = selector_weights(sel, wt)
    series = sorted(set.intersection(*[set(s[s.isin(SET_MEMBERS[eval_set])].index) for _, s in weights.values()]))
    rows = {c: [] for c in todo}
    t0 = time.time()
    for i, s in enumerate(series, 1):
        L, DL, S, DCM = load_series(s)
        for sel, wt, k in todo:
            w = topk_weights(weights[(sel, wt)][0].loc[s].to_numpy(), k)
            new_s, new_dcm = combine(S, DCM, w)
            row = {'series': s, 'set': eval_set, 'selector': sel, 'weighting': wt, 'k': k}
            row.update({f'w_{d}': w[j] for j, d in enumerate(DETECTORS)})
            row.update(scorer(L, DL, new_s, new_dcm, measures))
            rows[(sel, wt, k)].append(row)
        if i % 20 == 0 or i == len(series):
            print(f'  [{i}/{len(series)}] {s} | {time.time() - t0:.0f}s', flush=True)
    for c, r in rows.items():
        path = config_path(eval_set, *c)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pd.DataFrame(r).to_csv(path + '.tmp', index=False)
        os.replace(path + '.tmp', path)


def summarise():
    files = sorted(glob.glob(os.path.join(COMB_DIR, '*', '*.csv')))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    measures = MEASURES + [m for m in NOSMOOTH_MEASURES if m in df.columns]
    df = df.reindex(columns=[*df.columns, *[m for m in MEASURES if m not in df.columns]])
    summary = with_derived_labels(df.groupby(['set', 'selector', 'weighting', 'k'])[measures].mean().reset_index())
    summary['label_metric'] = summary.selector.map(label_of).fillna('')  # '' for avgens_*: a fixed subset
    summary.to_csv(os.path.join(OUTPUT_DIR, 'combination_summary.csv'), index=False)
    return summary


def best_on_val(summary, selectors):
    """(selector, weighting, k) with the highest val mean of the selector's own label metric."""
    chosen = []
    val = summary[summary.set == 'val']
    for sel in selectors:
        g = val[val.selector == sel]
        if g.empty:
            raise ValueError(f'no val results for {sel}: run --set val first')
        metric = g.label_metric.iloc[0]
        best = g.sort_values([metric, 'k'], ascending=[False, True]).iloc[0]
        chosen.append((sel, best.weighting, int(best.k)))
        print(f'{sel}: best on val = {best.weighting}, k = {best.k} (val {metric} {best[metric]:.3f})')
    return chosen


def self_check(scorer, series=('synthetic_batch_0', 'synthetic_batch_983')):
    """Uniform weights over the 10 detectors must give the stored AvgEns values, one-hot weights the detector's."""
    metrics = pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics.csv')).set_index(['series', 'algorithm'])
    worst = 0.0
    for s in series:
        L, DL, S, DCM = load_series(s)
        cases = [('avg_ens', np.ones(len(DETECTORS)) / len(DETECTORS)), ('tran_ad', np.eye(len(DETECTORS))[8]),
                 ('random_black_forest', np.eye(len(DETECTORS))[7])]
        for alg, w in cases:
            got = scorer(L, DL, *combine(S, DCM, w))
            diff = max(abs(got[m] - metrics.loc[(s, alg), m]) for m in MEASURES if not np.isnan(metrics.loc[(s, alg), m]))
            worst = max(worst, diff)
            print(f'{s} {alg:20s} max |diff| {diff:.1e}')
    print('SELF-CHECK', 'OK' if worst < 1e-5 else 'FAILED')
    return worst < 1e-5


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--set', choices=sorted(SET_MEMBERS), help="paper = train + val (selectors trained without val)")
    p.add_argument('--selectors', nargs='+',
                   default=[f'convnet_w32_sqrtw-lr1e-3_{m}' for m in MEASURES])
    p.add_argument('--k', nargs='+', type=int, default=DEFAULT_K,
                   help='top-N mixing: number N of detectors mixed (not the k of NDCG@k / aVUSi@k)')
    p.add_argument('--weightings', nargs='+', choices=DEFAULT_WEIGHTINGS, default=DEFAULT_WEIGHTINGS)
    p.add_argument('--from-val', action='store_true', help='with --set test: only the best configuration per selector')
    p.add_argument('--no-smoothing', nargs='*', type=int, choices=[5, 1], metavar='K',
                   help='also NDCG@K and aVUSi@K with w = 0 for the cutoffs K given (default both 5 and 1): '
                        + ', '.join(NOSMOOTH_MEASURES))
    p.add_argument('--self-check', action='store_true')
    args = p.parse_args(argv)
    scorer = Scorer()
    if args.self_check:
        sys.exit(0 if self_check(scorer) else 1)
    if args.set is None:
        p.error('--set is required')
    if args.set == 'test' and args.from_val:
        configs = best_on_val(summarise(), args.selectors)
    else:
        configs = [(s, wt, k) for s in args.selectors for wt in args.weightings for k in args.k]
    measures = list(MEASURES)
    if args.no_smoothing is not None:
        ks = args.no_smoothing or [5, 1]
        measures += [m for m, (k, _) in NOSMOOTH_MEASURES.items() if k in ks]
    run(args.set, configs, scorer, measures)
    summary = summarise()
    show = summary[summary.set == args.set].drop(columns='set')
    print(show.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
