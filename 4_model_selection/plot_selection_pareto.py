"""
Pareto view of the selectors on the two base measures: mean VUS-PR (x) against mean NDCG@k (y) per selector, one panel
per (cutoff k, decision): one detector chosen per series (vote) or the top-N mix (avg-topN). The base detectors (grey)
and AvgEns (orange) are drawn in every panel for reference; points on the Pareto front (no other point is at least as
good on both measures and better on one) have a black edge and are joined by a dashed line. Error bars: 95% bootstrap
confidence interval of each mean (series resampled with replacement, the same resample for all points). The star is the
utopia point (best mean VUS-PR and best mean NDCG@k among the points of the panel); the dotted curves are levels of the
relative distance to it, d = sqrt(((U_x - x) / U_x)^2 + ((U_y - y) / U_y)^2), given for each selector in the legend
(the closest one in bold). Same inputs as plot_selection_boxplots.py.

    python 4_model_selection/plot_selection_pareto.py --tag noval-sqrtw-lr1e-3                    # k = 5 and k = 1
    python 4_model_selection/plot_selection_pareto.py --tag noval-sqrtw-lr1e-3 --set paper        # train series
    python 4_model_selection/plot_selection_pareto.py --tag d5-noval-sqrtw-lr1e-3 --subset d5 --ks 1

Output: figures/model_selection/pareto_<set>_<pool>_<model>_w<window>_<tag>_<decision>[_bal-<subset>]_w<w>.{pdf,png}
        (w: DCM smoothing window of NDCG@k on the y axis, always written)
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DETECTOR_SUBSETS, DETECTORS, OUTPUT_DIR, REPO_DIR, SET_MEMBERS, VUS_PR, ndcg_name, parse_name  # noqa: E402
from plot_selection_boxplots import (DETECTOR_NAMES, PARAMS_NOTE, K_LABELS, KW_LABELS, MEASURE_NAMES, PALETTE, SELECTOR_COLORS,  # noqa: E402
                                     data_desc, long_table, measure_of)

N_BOOT = 2000


def bootstrap_ci(table, cols, n_boot=N_BOOT, seed=0):
    """95% percentile CI of the mean of each column per algorithm; the series are resampled jointly for all
    algorithms. Returns {col: DataFrame(algorithm -> lo, hi)}."""
    rng = np.random.default_rng(seed)
    out = {}
    series = np.sort(table.series.unique())
    idx = rng.integers(0, len(series), size=(n_boot, len(series)))
    for c in cols:
        wide = table.pivot_table(index='series', columns='algorithm', values=c).reindex(series)
        boots = np.nanmean(wide.to_numpy()[idx], axis=1)  # (n_boot, n_algorithms)
        out[c] = pd.DataFrame({'lo': np.nanpercentile(boots, 2.5, axis=0), 'hi': np.nanpercentile(boots, 97.5, axis=0)},
                              index=wide.columns)
    return out


def utopia_distance(x, y, ux, uy):
    return np.sqrt(((ux - x) / ux) ** 2 + ((uy - y) / uy) ** 2)


def pareto_front(points):
    """Index of the points not dominated on both columns (larger is better)."""
    keep = []
    for i, (x, y) in points.iterrows():
        dominated = ((points.iloc[:, 0] >= x) & (points.iloc[:, 1] >= y)
                     & ((points.iloc[:, 0] > x) | (points.iloc[:, 1] > y))).any()
        if not dominated:
            keep.append(i)
    return keep


def panel(ax, means, nd, title, ci, margin=0.08):
    """means: algorithm -> (VUS_PR, nd) for the rows to draw; ci: bootstrap_ci output. Selectors are coloured by their
    label (legend); the axes are zoomed on the selectors, with the reference points (detectors, AvgEns) near them."""
    sel = means[[measure_of(n) is not None for n in means.index]]
    lo_x, lo_y = sel[VUS_PR].min() - margin, sel[nd].min() - margin
    means = means[(means[VUS_PR] >= lo_x) & (means[nd] >= lo_y) | means.index.isin(sel.index)]
    ux, uy = means[VUS_PR].max(), means[nd].max()
    dist = utopia_distance(sel[VUS_PR], sel[nd], ux, uy)
    best = dist.idxmin()
    front = pareto_front(means[[VUS_PR, nd]])
    line = means.loc[front].sort_values(VUS_PR)
    ax.plot(line[VUS_PR], line[nd], ls='--', color='#555555', lw=1, zorder=1, label='Pareto front')
    for name, r in means.iterrows():
        m = measure_of(name)
        edge = dict(edgecolor='black', linewidth=1.6) if name in front else dict(edgecolor='none')
        color = SELECTOR_COLORS[m] if m is not None else PALETTE.get(name, '#BBBBBB')
        xe = [[r[VUS_PR] - ci[VUS_PR].lo[name]], [ci[VUS_PR].hi[name] - r[VUS_PR]]]
        ye = [[r[nd] - ci[nd].lo[name]], [ci[nd].hi[name] - r[nd]]]
        ax.errorbar(r[VUS_PR], r[nd], xerr=xe, yerr=ye, fmt='none', ecolor=color, elinewidth=1.1 if m else 0.8,
                    capsize=2.5 if m else 1.5, alpha=0.8, zorder=2)
        if m is not None:  # selectors trained on a w = 0 label: triangles
            ax.scatter(r[VUS_PR], r[nd], s=150, color=color, zorder=3, label=f'{name} (d = {dist[name]:.3f})',
                       marker='^' if parse_name(m)[1].get('w') == 0 else 'o', **edge)
        else:
            ax.scatter(r[VUS_PR], r[nd], s=55, color=color, marker='s' if name == 'AvgEns' else 'D', zorder=2,
                       **edge)
            ax.annotate(name, (r[VUS_PR], r[nd]), xytext=(5, -10), textcoords='offset points', fontsize=8.5,
                        color=color if name == 'AvgEns' else '#555555')
    xs = pd.concat([means[VUS_PR], ci[VUS_PR].loc[means.index].stack(), pd.Series([ux])])
    ys = pd.concat([means[nd], ci[nd].loc[means.index].stack(), pd.Series([uy])])
    pad_x, pad_y = 0.06 * (xs.max() - xs.min()) + 0.004, 0.06 * (ys.max() - ys.min()) + 0.004
    xlim, ylim = (xs.min() - pad_x, xs.max() + pad_x), (ys.min() - pad_y, ys.max() + pad_y)
    gx, gy = np.meshgrid(np.linspace(*xlim, 300), np.linspace(*ylim, 300))
    levels = np.round(np.linspace(0, 1, 6)[1:] * dist.max(), 3)
    cs = ax.contour(gx, gy, utopia_distance(gx, gy, ux, uy), levels=levels, colors='#999999', linestyles=':',
                    linewidths=0.9, zorder=0)
    ax.clabel(cs, fontsize=7, fmt='%.3f')
    ax.scatter(ux, uy, marker='*', s=320, color='gold', edgecolor='black', linewidth=1, zorder=5, label='utopia')
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    leg = ax.legend(fontsize=8, loc='best', framealpha=0.9)
    for text in leg.get_texts():
        if text.get_text().startswith(best + ' ('):
            text.set_weight('bold')
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(f'mean {MEASURE_NAMES[VUS_PR]}')
    ax.set_ylabel(f'mean {MEASURE_NAMES[nd]}')
    ax.grid(alpha=0.3)
    return dist.sort_values()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--set', choices=sorted(SET_MEMBERS), default='test')
    p.add_argument('--model', default='convnet')
    p.add_argument('--window-size', type=int, default=32)
    p.add_argument('--tag', default='noval-sqrtw-lr1e-3')
    p.add_argument('--decision', choices=['vote', 'mean_prob'], default='vote')
    p.add_argument('--subset', choices=sorted(DETECTOR_SUBSETS))
    p.add_argument('--ks', nargs='+', type=int, choices=sorted(K_LABELS), default=[5, 1],
                   help='cutoffs k of NDCG@k, one row each (only those with trained selectors are drawn)')
    p.add_argument('--w', type=int, choices=[10, 0], default=10,
                   help='smoothing window of NDCG@k on the y axis; --w 0 draws the selectors trained on the w = 10 '
                        'and on the w = 0 labels (triangles); the file name ends with _w<w>')
    p.add_argument('--test-subset', metavar='NAME', help='class-balanced test subset (union over labels)')
    p.add_argument('--no-detectors', action='store_true', help='leave out the base detectors')
    p.add_argument('--no-title', action='store_true')
    args = p.parse_args(argv)

    prefix = f'{args.model}_w{args.window_size}_{args.tag}'
    subsets = (pd.read_csv(os.path.join(OUTPUT_DIR, 'test_subsets', args.test_subset + '.csv'))
               if args.test_subset else None)
    rows = []
    for k in args.ks:
        candidates = K_LABELS[k] if args.w == 10 else [*K_LABELS[k], *KW_LABELS[(k, 0)][1:]]
        labels = [m for m in candidates
                  if os.path.exists(os.path.join(OUTPUT_DIR, 'predictions', f'{prefix}_{m}.csv'))]
        if len(labels) < 2:
            print(f'k = {k}: fewer than two selectors trained, skipped')
            continue
        table = long_table(args.set, [('', prefix)], args.decision, weightings=('average',), static=False,
                           subset=args.subset, labels=labels)
        if subsets is not None:
            table = table[table.series.isin(subsets.series)]
        rows.append((k, labels, table))
    if not rows:
        p.error('no selectors to draw')

    detectors = DETECTOR_SUBSETS[args.subset] if args.subset else DETECTORS
    fig, axes = plt.subplots(len(rows), 2, figsize=(13, 5.6 * len(rows)), squeeze=False)
    for (k, labels, table), ax_row in zip(rows, axes):
        nd = ndcg_name(k, args.w)
        means = table.groupby('algorithm')[[VUS_PR, nd]].mean()
        base = means.loc[[n for n in means.index if n == 'AvgEns' or
                          (not args.no_detectors and n in {DETECTOR_NAMES[d] for d in detectors})]]
        is_sel = [measure_of(n) is not None for n in means.index]
        single = means[[s and 'avg-top' not in n for s, n in zip(is_sel, means.index)]]
        mixed = means[[s and 'avg-top' in n for s, n in zip(is_sel, means.index)]]
        ci = bootstrap_ci(table, [VUS_PR, nd])
        d1 = panel(ax_row[0], pd.concat([single, base]), nd, f'k = {k}: one detector per series ({args.decision})', ci)
        d2 = panel(ax_row[1], pd.concat([mixed, base]), nd, f'k = {k}: top-N mix of the selected detectors (avg)', ci)
        print(f'--- k = {k}')
        print(pd.concat([single, mixed]).assign(d_utopia=pd.concat([d1, d2])).round(3).to_string())
    n = rows[0][2].series.nunique()
    pool = f'{len(detectors)} detectors'
    set_desc = {'paper': "train set (the selectors' training series, in-sample)", 'test': 'test set'}.get(
        args.set, f'{args.set} set')
    if not args.no_title:
        fig.suptitle(f'Synthetic, {set_desc} ({n} series), {pool}: selectors {prefix}, mean VUS-PR vs mean NDCG@k'
                     f'{" without DCM smoothing (w = 0)" if args.w == 0 else ""}\n'
                     f'{data_desc(prefix, rows[0][1])}\nBlack edge and dashed line: Pareto front (no other point is '
                     f'better on both measures); grey diamonds: base detectors near the selectors; orange square: AvgEns\n'
                     f'Bars: 95% bootstrap CI of the mean ({N_BOOT} resamples of the series); star: utopia (best mean of '
                     f'each measure in the panel); dotted: relative distance d to it (legend, closest in bold)\n'
                     f'MS-<label>: selector trained on that label'
                     f'{" (triangles: on the label without DCM smoothing, w=0); " if args.w == 0 else "; "}'
                     f'{PARAMS_NOTE}',
                     fontsize=10, y=1.0, va='bottom')
    fig.tight_layout()
    pool_tag = args.subset or f'd{len(DETECTORS)}'
    stem = os.path.join(REPO_DIR, 'figures', 'model_selection',
                        f'pareto_{args.set}_{pool_tag}_{prefix}_{args.decision}'
                        + (f'_bal-{args.test_subset}' if args.test_subset else '') + f'_w{args.w}')
    for ext in ('pdf', 'png'):
        fig.savefig(f'{stem}.{ext}', dpi=300, bbox_inches='tight')
    print(f'Saved {os.path.relpath(stem, REPO_DIR)}.pdf and .png')


if __name__ == '__main__':
    main()
