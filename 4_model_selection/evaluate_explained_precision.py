"""
External criterion for the selectors, independent of VUS-PR, NDCG@k, aVUSi@k, AddC@k and HarC@k: explained precision
at the top q of the timestamps (EP@q, default q = 1%).

Per series and algorithm (a detector, the AvgEns of the pool, or a selector's choice / avg-topN mix, combined as in
evaluate_combination.py), the ceil(q * T) timestamps with the highest anomaly score S are the predicted anomalies P:

    EP@q = (1 / |P|) * sum_{t in P} 1[t is a true anomaly] * NDCG@k(DL[t, :], DCM'[t, :])

with DCM' the DCM smoothed with window w and softmax-normalised, as in IndependentNDCG (interpretability_metrics.py),
and NDCG@k of one row from sklearn.metrics.ndcg_score. EP@q = 1 only if every predicted timestamp is an anomaly and its
true anomalous dimensions are ranked first; a false positive counts 0. Also written: its two factors, the precision
at q (share of P that is a true anomaly) and the mean NDCG@k over the true positives of P, so EP = precision * NDCG_TP.

Planned comparison (fixed before the results): on the test set, the selectors trained on aVUSi@1 against those trained
on AddC@1 and HarC@1 (labels at w = 0), primary EP@1% with k = 1, w = 0, for the avg-topN mix and the one-detector
choice; paired two-sided Wilcoxon signed-rank test over the series.

    python 4_model_selection/evaluate_explained_precision.py                         # test set, pool d7
    python 4_model_selection/evaluate_explained_precision.py --q 0.01 0.05 --decision vote

Output: results/settings_six/model_selection/explained_precision/<set>_<pool>_<prefix>.csv (one row per series,
algorithm, q, k, w) and the summary and tests printed and written next to it (_summary.csv, _tests.csv).
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import wilcoxon
from sklearn.metrics import ndcg_score

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODULE_DIR)
from common import DETECTOR_SUBSETS, DETECTORS, OUTPUT_DIR, REPO_DIR, SELECTOR_LABELS, SET_MEMBERS  # noqa: E402
from evaluate_combination import combine, load_series  # noqa: E402  (puts 3_metric_calculator on sys.path)
from plot_selection_boxplots import DETECTOR_NAMES, SELECTOR_NAMES  # noqa: E402
from utils import estimate_dimension_contribution_by_anomaly_score_with_a_buffer as smooth_dcm  # noqa: E402

KW = [(1, 0), (5, 0), (1, 10), (5, 10)]
OUT_DIR = os.path.join(OUTPUT_DIR, 'explained_precision')


def explained_precision(DL, S, DCM, q, kw):
    """{(k, w): (EP, precision, mean NDCG over the true positives)} of one combined S (T,), DCM (T, d)."""
    T = len(S)
    n_pred = max(1, math.ceil(q * T))
    pred = np.argsort(-S, kind='stable')[:n_pred]
    y_true = DL.sum(axis=1) >= 1
    tp = pred[y_true[pred]]
    out = {}
    for k, w in kw:
        if len(tp) == 0:
            out[(k, w)] = (0.0, 0.0, np.nan)
            continue
        dcm = softmax(smooth_dcm(S, DCM, smoothing_window=w), axis=1)
        ndcg = ndcg_score(DL[tp], dcm[tp], k=k) if len(tp) > 1 else ndcg_score(
            np.vstack([DL[tp], DL[tp]]), np.vstack([dcm[tp], dcm[tp]]), k=k)  # sklearn needs two rows
        prec = len(tp) / n_pred
        out[(k, w)] = (prec * ndcg, prec, ndcg)
    return out


def algorithm_weights(eval_set, pool, pool_name, prefix, decision, top_n):
    """{algorithm display name: DataFrame series -> weights over DETECTORS (n,)}; detectors and AvgEns are the same
    for every series."""
    idx = {d: i for i, d in enumerate(DETECTORS)}
    fixed = {DETECTOR_NAMES[d]: np.eye(len(DETECTORS))[idx[d]] for d in pool}
    avg = np.zeros(len(DETECTORS))
    avg[[idx[d] for d in pool]] = 1 / len(pool)
    fixed['AvgEns'] = avg
    per_series = {}
    sel = pd.read_csv(os.path.join(OUTPUT_DIR, 'selection_per_series.csv'))
    sel = sel[sel.set.isin(SET_MEMBERS[eval_set]) & (sel.decision == decision)]
    for m in SELECTOR_LABELS:
        one = sel[sel.selector == f'{prefix}_{m}']
        if len(one):
            per_series[SELECTOR_NAMES[m]] = {s: np.eye(len(DETECTORS))[idx[d]] for s, d in zip(one.series, one.detector)}
        path = os.path.join(OUTPUT_DIR, 'combination', eval_set, f'{prefix}_{m}__average_k{top_n}.csv')
        if os.path.exists(path):
            comb = pd.read_csv(path)
            w = comb[[f'w_{d}' for d in DETECTORS]].to_numpy(dtype=float)
            per_series[f'{SELECTOR_NAMES[m]} avg-top{top_n}'] = dict(zip(comb.series, w))
    return fixed, per_series


def paired_tests(df, q, k, w, pairs):
    sub = df[(df.q == q) & (df.k == k) & (df.w == w)].pivot(index='series', columns='algorithm', values='EP')
    rows = []
    for a, b in pairs:
        if a not in sub or b not in sub:
            continue
        x = (sub[a] - sub[b]).dropna()
        p = wilcoxon(x).pvalue if (x != 0).any() else 1.0
        rows.append({'q': q, 'k': k, 'w': w, 'a': a, 'b': b, 'mean_a': sub[a].mean(), 'mean_b': sub[b].mean(),
                     'mean_diff': x.mean(), 'p_wilcoxon': p, 'a_better': (x > 0).mean(), 'tie': (x == 0).mean(),
                     'n': len(x)})
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--set', choices=sorted(SET_MEMBERS), default='test')
    p.add_argument('--subset', choices=sorted(DETECTOR_SUBSETS), default='d7')
    p.add_argument('--prefix', default='convnet_w32_d7-noval-sqrtw-lr1e-3', help='selectors <prefix>_<label>')
    p.add_argument('--decision', choices=['vote', 'mean_prob'], default='mean_prob')
    p.add_argument('--top-n', type=int, default=3)
    p.add_argument('--q', nargs='+', type=float, default=[0.01], help='share of timestamps taken as anomalies')
    p.add_argument('--limit', type=int, help='only the first N series (quick check)')
    args = p.parse_args(argv)

    pool = DETECTOR_SUBSETS[args.subset]
    fixed, per_series = algorithm_weights(args.set, pool, args.subset, args.prefix, args.decision, args.top_n)
    series = sorted(set.intersection(*[set(v) for v in per_series.values()])) if per_series else None
    if not series:
        raise SystemExit('no selector results')
    series = series[:args.limit] if args.limit else series
    print(f'{args.set}: {len(series)} series, {len(fixed) + len(per_series)} algorithms, q = {args.q}')

    rows, t0 = [], time.time()
    for i, s in enumerate(series, 1):
        L, DL, S, DCM = load_series(s)
        DL = DL.astype(float)
        weights = {**fixed, **{a: v[s] for a, v in per_series.items()}}
        cache = {}
        for alg, w in weights.items():
            key = tuple(np.round(w, 12))
            if key not in cache:  # a one-detector selector repeats a detector: compute once
                new_s, new_dcm = combine(S, DCM, w)
                cache[key] = {q: explained_precision(DL, new_s, new_dcm, q, KW) for q in args.q}
            for q, res in cache[key].items():
                for (k, w_), (ep, prec, ndcg) in res.items():
                    rows.append({'series': s, 'algorithm': alg, 'q': q, 'k': k, 'w': w_, 'EP': ep, 'precision': prec,
                                 'NDCG_TP': ndcg})
        if i % 20 == 0 or i == len(series):
            print(f'  [{i}/{len(series)}] {s} | {time.time() - t0:.0f}s', flush=True)
    df = pd.DataFrame(rows)

    os.makedirs(OUT_DIR, exist_ok=True)
    stem = os.path.join(OUT_DIR, f'{args.set}_{args.subset}_{args.prefix}_{args.decision}_top{args.top_n}'
                        + (f'_first{args.limit}' if args.limit else ''))
    df.to_csv(stem + '.csv', index=False)
    summary = df.groupby(['q', 'k', 'w', 'algorithm'])[['EP', 'precision', 'NDCG_TP']].mean().reset_index()
    summary.to_csv(stem + '_summary.csv', index=False)

    av, ad, ha = (SELECTOR_NAMES[m] for m in ('AVUSI-k1-w0-M50-L64', 'ADDC-k1-w0-L64', 'HARC-k1-w0-L64'))
    pairs = [(f'{av} avg-top{args.top_n}', f'{ad} avg-top{args.top_n}'), (f'{av} avg-top{args.top_n}', f'{ha} avg-top{args.top_n}'),
             (av, ad), (av, ha)]
    tests = pd.concat([paired_tests(df, q, k, w, pairs) for q in args.q for k, w in KW], ignore_index=True)
    tests.to_csv(stem + '_tests.csv', index=False)
    pd.set_option('display.width', 200)
    for q in args.q:
        for k, w in KW:
            sub = summary[(summary.q == q) & (summary.k == k) & (summary.w == w)].sort_values('EP', ascending=False)
            print(f'\n--- EP@{q:g}, NDCG@{k}, w = {w}\n{sub[["algorithm", "EP", "precision", "NDCG_TP"]].round(4).to_string(index=False)}')
    print('\nPaired tests (aVUSi selector vs AddC / HarC selectors):')
    print(tests.round(4).to_string(index=False))
    print(f'Saved {os.path.relpath(stem, REPO_DIR)}.csv, _summary.csv, _tests.csv')


if __name__ == '__main__':
    main()
