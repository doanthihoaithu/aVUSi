"""
How differently the selector labels rank the detectors of a pool: for each series, the detectors are ranked by every
label measure (VUS-PR, NDCG@k, aVUSi@k, AddC@k, HarC@k); Kendall's tau_b between two rankings is averaged over the
series (left heatmap, as Fig. 7 of the paper). Right heatmap: share of series whose best detector (the selector's
class label; ties to the first in common.DETECTORS, as build_labels.py) is the same under the two measures. One row
of panels per (k, w).

    python 4_model_selection/plot_kendall_tau.py                          # test series, pool d7, k=1 w=0 and k=5 w=10
    python 4_model_selection/plot_kendall_tau.py --set paper --subset d5
    python 4_model_selection/plot_kendall_tau.py --all-detectors          # the 10 detectors

Output: figures/model_selection/kendall_tau_<set>_<pool>_<k<k>w<w>...>.{pdf,png} and a .csv with both matrices
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DETECTOR_SUBSETS, DETECTORS, MEASURES_ALL, NOSMOOTH_MEASURES, OUTPUT_DIR, REPO_DIR,  # noqa: E402
                    SELECTOR_LABELS, SET_MEMBERS, VUS_PR, avusi_name, ndcg_name, with_derived_labels)
from plot_ndcg_vs_k import save  # noqa: E402
from plot_selection_boxplots import DETECTOR_NAMES, SELECTOR_NAMES  # noqa: E402

sys.path.insert(0, os.path.join(REPO_DIR, '3_metric_calculator'))
from metrics.names import short_name  # noqa: E402

KW_GRID = [(1, 0), (5, 10)]


def label_measures(k, w):
    return [VUS_PR, ndcg_name(k, w), avusi_name(k, w), f'ADDC-k{k}-w{w}-L64', f'HARC-k{k}-w{w}-L64']


def load(eval_set, pool):
    df = pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics.csv'))
    df = df[df.set.isin(SET_MEMBERS[eval_set]) & df.algorithm.isin(pool)]
    return with_derived_labels(df)


def load_avgens(eval_set, pool_name):
    """Rows of the AvgEns over the pool (evaluate_combination.py avgens_<pool>), algorithm = 'AvgEns'."""
    n = len(DETECTOR_SUBSETS.get(pool_name, DETECTORS))
    path = os.path.join(OUTPUT_DIR, 'combination', eval_set, f'avgens_{pool_name}__average_k{n}.csv')
    if not os.path.exists(path):
        raise SystemExit(f'{path} missing: run evaluate_combination.py --set {eval_set} --selectors avgens_{pool_name}')
    out = pd.read_csv(path).assign(algorithm='AvgEns')
    return with_derived_labels(out.reindex(columns=['series', 'algorithm', *MEASURES_ALL, *NOSMOOTH_MEASURES]))


def load_selectors(eval_set, pool_name, prefix, decision, top_n):
    """Rows of the selectors '<prefix>_<label>' (one detector per series, `decision`; and the avg-top<top_n> mix of
    evaluate_combination.py) and of the AvgEns over the pool, with the measure columns of metrics.csv; algorithm =
    display name. Only the labels with a prediction file."""
    keep = ['series', 'algorithm', *MEASURES_ALL, *NOSMOOTH_MEASURES]
    labels = [m for m in SELECTOR_LABELS
              if os.path.exists(os.path.join(OUTPUT_DIR, 'predictions', f'{prefix}_{m}.csv'))]
    sel = pd.read_csv(os.path.join(OUTPUT_DIR, 'selection_per_series.csv'))
    sel = sel[sel.set.isin(SET_MEMBERS[eval_set]) & (sel.decision == decision)]
    frames = []
    for m in labels:
        one = sel[sel.selector == f'{prefix}_{m}']
        if len(one):
            frames.append(one.assign(algorithm=SELECTOR_NAMES[m]))
        path = os.path.join(OUTPUT_DIR, 'combination', eval_set, f'{prefix}_{m}__average_k{top_n}.csv')
        if os.path.exists(path):
            frames.append(pd.read_csv(path).assign(algorithm=f'{SELECTOR_NAMES[m]} avg-top{top_n}'))
    n = len(DETECTOR_SUBSETS.get(pool_name, DETECTORS))
    path = os.path.join(OUTPUT_DIR, 'combination', eval_set, f'avgens_{pool_name}__average_k{n}.csv')
    if os.path.exists(path):
        frames.append(pd.read_csv(path).assign(algorithm='AvgEns'))
    if not frames:
        raise SystemExit(f'no selector results for {prefix} on {eval_set}')
    out = pd.concat([f.reindex(columns=keep) for f in frames], ignore_index=True)
    return with_derived_labels(out)


def matrices(df, measures, pool):
    """(mean Kendall tau_b, share of equal best detector) between every two measures, as DataFrames."""
    wide = {m: df.pivot(index='series', columns='algorithm', values=m).dropna()[pool] for m in measures}
    best = {m: wide[m].idxmax(axis=1) for m in measures}  # column order = tie order of build_labels.py
    n = len(measures)
    tau, same = np.eye(n), np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = wide[measures[i]].to_numpy(), wide[measures[j]].to_numpy()
            taus = [kendalltau(x, y).statistic for x, y in zip(a, b)]
            tau[i, j] = tau[j, i] = np.nanmean(taus)
            same[i, j] = same[j, i] = (best[measures[i]] == best[measures[j]]).mean()
    names = [short_name(m) for m in measures]
    return pd.DataFrame(tau, names, names), pd.DataFrame(same, names, names)


def mean_ranks(df, measures, pool):
    """Mean rank (1 = best, ties averaged) of every algorithm over the series, one column per measure."""
    names = {a: DETECTOR_NAMES.get(a, a) for a in pool}
    return pd.DataFrame({short_name(m): df.pivot(index='series', columns='algorithm', values=m).dropna()[pool]
                        .rank(axis=1, ascending=False).mean() for m in measures}).rename(index=names).sort_values(
        short_name(measures[2]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--set', choices=sorted(SET_MEMBERS), default='test')
    p.add_argument('--subset', choices=sorted(DETECTOR_SUBSETS), default='d7')
    p.add_argument('--all-detectors', action='store_true', help='the 10 detectors instead of --subset')
    p.add_argument('--kw', nargs='+', metavar='K,W', default=[f'{k},{w}' for k, w in KW_GRID],
                   help='(k, w) of the rows of panels (default: 1,0 5,10)')
    p.add_argument('--avgens', action='store_true', help='also rank the AvgEns over the pool')
    p.add_argument('--selectors', metavar='PREFIX',
                   help='also rank the selectors <PREFIX>_<label> (one detector per series and avg-top<N> mix) and '
                        'the AvgEns of the pool, e.g. convnet_w32_d7-noval-sqrtw-lr1e-3')
    p.add_argument('--decision', choices=['vote', 'mean_prob'], default='mean_prob',
                   help='decision of the one-detector selectors (with --selectors)')
    p.add_argument('--top-n', type=int, default=3, help='N of the avg-topN mix (with --selectors)')
    args = p.parse_args(argv)
    grid = [tuple(int(x) for x in kw.split(',')) for kw in args.kw]

    pool = list(DETECTORS if args.all_detectors else DETECTOR_SUBSETS[args.subset])
    pool_name = f'd{len(DETECTORS)}' if args.all_detectors else args.subset
    df = load(args.set, pool)
    suffix = ''
    if args.avgens and not args.selectors:
        extra = load_avgens(args.set, pool_name)
        df = pd.concat([df, extra[extra.series.isin(df.series)]], ignore_index=True)
        pool.append('AvgEns')
        suffix = '_with_avgens'
    if args.selectors:
        extra = load_selectors(args.set, pool_name, args.selectors, args.decision, args.top_n)
        extra = extra[extra.series.isin(df.series)]
        df = pd.concat([df, extra], ignore_index=True)
        pool += list(dict.fromkeys(extra.algorithm))
        suffix = f'_with_{args.selectors}_{args.decision}_top{args.top_n}'
    n_series = df.series.nunique()

    fig, axes = plt.subplots(len(grid), 2, figsize=(10, 4.6 * len(grid)), squeeze=False)
    rows = []
    for (k, w), (ax_tau, ax_same) in zip(grid, axes):
        tau, same = matrices(df, label_measures(k, w), pool)
        for name, mat, ax, cmap, vmin in (('kendall_tau_b', tau, ax_tau, 'RdBu_r', -1),
                                          ('share_same_best', same, ax_same, 'Blues', 0)):
            sns.heatmap(mat, ax=ax, annot=True, fmt='.2f', cmap=cmap, vmin=vmin, vmax=1, square=True,
                        cbar_kws={'shrink': 0.8}, annot_kws={'fontsize': 10})
            ax.tick_params(axis='x', rotation=30)
            ax.tick_params(axis='y', rotation=0)
            plt.setp(ax.get_xticklabels(), ha='right', rotation_mode='anchor')
            long = mat.stack().rename('value')
            long.index.names = ['measure_a', 'measure_b']
            rows.append(long.reset_index().assign(k=k, w=w, statistic=name))
        what = 'algorithm' if args.selectors or args.avgens else 'detector'
        ax_tau.set_title(f"k = {k}, w = {w}: mean Kendall's $\\tau_b$ of the {what} rankings", fontsize=11)
        ax_same.set_title(f'k = {k}, w = {w}: share of series with the same best {what}', fontsize=11)
        print(f'--- k = {k}, w = {w}\nKendall tau_b:\n{tau.round(3)}\nsame best {what}:\n{same.round(3)}')
        if args.selectors or args.avgens:
            ranks = mean_ranks(df, label_measures(k, w), pool)
            print(f'mean rank per measure (1 = best of {len(pool)}):\n{ranks.round(2)}')
            ranks.to_csv(os.path.join(REPO_DIR, 'figures', 'model_selection', f'mean_rank_{args.set}_{pool_name}'
                                      f'{suffix}_k{k}w{w}.csv'))
    set_desc = {'paper': 'train set (973 paper series)', 'test': 'test set'}.get(args.set, f'{args.set} set')
    detectors = [d for d in pool if d in DETECTOR_NAMES]
    ranked = (f'{len(pool)} algorithms ranked: the {len(detectors)} detectors, AvgEns over them and the selectors '
              f'{args.selectors} (one detector, {args.decision}; avg-top{args.top_n} mix)\n' if args.selectors else
              f'{len(pool)} algorithms ranked: the {len(detectors)} detectors and the AvgEns over them\n'
              if args.avgens else '')
    fig.suptitle(f'Synthetic, {set_desc} ({n_series} series), {len(detectors)} detectors '
                 f'({", ".join(DETECTOR_NAMES[d] for d in detectors)}): agreement between the selector labels\n'
                 f'{ranked}'
                 f'Parameters: VUS-PR L=64; aVUSi@k M=50, L=64; AddC@k, HarC@k: arithmetic, harmonic mean of '
                 f'VUS-PR and NDCG@k; w: DCM smoothing window', fontsize=11)
    fig.tight_layout()
    stem = os.path.join(REPO_DIR, 'figures', 'model_selection',
                        f'kendall_tau_{args.set}_{pool_name}_' + '_'.join(f'k{k}w{w}' for k, w in grid) + suffix)
    pd.concat(rows).to_csv(stem + '.csv', index=False)
    save(fig, stem)


if __name__ == '__main__':
    main()
