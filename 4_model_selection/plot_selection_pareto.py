"""
Pareto view of the selectors on the two base measures: mean VUS-PR (x) against mean NDCG@k (y) per selector, one panel
per (cutoff k, decision): one detector chosen per series (vote) or the top-N mix (avg-topN). The base detectors (grey)
and AvgEns (orange) are drawn in every panel for reference; points on the Pareto front (no other point is at least as
good on both measures and better on one) have a black edge and are joined by a dashed line. Same inputs as
plot_selection_boxplots.py.

    python 4_model_selection/plot_selection_pareto.py --tag noval-sqrtw-lr1e-3                    # k = 5 and k = 1
    python 4_model_selection/plot_selection_pareto.py --tag noval-sqrtw-lr1e-3 --set paper        # train series
    python 4_model_selection/plot_selection_pareto.py --tag d5-noval-sqrtw-lr1e-3 --subset d5 --ks 1

Output: figures/model_selection/pareto_<set>_<pool>_<model>_w<w>_<tag>_<decision>[_bal-<subset>].{pdf,png}
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DETECTOR_SUBSETS, DETECTORS, OUTPUT_DIR, REPO_DIR, SET_MEMBERS  # noqa: E402
from plot_selection_boxplots import (DETECTOR_NAMES, K_LABELS, MEASURE_NAMES, PALETTE, SELECTOR_COLORS,  # noqa: E402
                                     data_desc, long_table, measure_of)

NDCG_OF = {5: 'NDCG', 1: 'NDCG1'}


def pareto_front(points):
    """Index of the points not dominated on both columns (larger is better)."""
    keep = []
    for i, (x, y) in points.iterrows():
        dominated = ((points.iloc[:, 0] >= x) & (points.iloc[:, 1] >= y)
                     & ((points.iloc[:, 0] > x) | (points.iloc[:, 1] > y))).any()
        if not dominated:
            keep.append(i)
    return keep


def panel(ax, means, nd, title, margin=0.08):
    """means: algorithm -> (VUS_PR, nd) for the rows to draw. Selectors are coloured by their label (legend); the
    axes are zoomed on the selectors, with the reference points (detectors, AvgEns) that fall near them."""
    sel = means[[measure_of(n) is not None for n in means.index]]
    lo_x, lo_y = sel.VUS_PR.min() - margin, sel[nd].min() - margin
    means = means[(means.VUS_PR >= lo_x) & (means[nd] >= lo_y) | means.index.isin(sel.index)]
    front = pareto_front(means[['VUS_PR', nd]])
    line = means.loc[front].sort_values('VUS_PR')
    ax.plot(line.VUS_PR, line[nd], ls='--', color='#555555', lw=1, zorder=1, label='Pareto front')
    for name, r in means.iterrows():
        m = measure_of(name)
        edge = dict(edgecolor='black', linewidth=1.6) if name in front else dict(edgecolor='none')
        if m is not None:
            ax.scatter(r.VUS_PR, r[nd], s=150, color=SELECTOR_COLORS[m], zorder=3, label=name, **edge)
        else:
            color = PALETTE.get(name, '#BBBBBB')
            ax.scatter(r.VUS_PR, r[nd], s=55, color=color, marker='s' if name == 'AvgEns' else 'D', zorder=2,
                       **edge)
            ax.annotate(name, (r.VUS_PR, r[nd]), xytext=(5, -10), textcoords='offset points', fontsize=8.5,
                        color=color if name == 'AvgEns' else '#555555')
    xs, ys = means.VUS_PR, means[nd]
    pad_x, pad_y = 0.08 * (xs.max() - xs.min()) + 0.005, 0.08 * (ys.max() - ys.min()) + 0.005
    ax.set_xlim(xs.min() - pad_x, xs.max() + pad_x)
    ax.set_ylim(ys.min() - pad_y, ys.max() + pad_y)
    ax.legend(fontsize=8.5, loc='lower left', framealpha=0.9)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel('mean VUS-PR')
    ax.set_ylabel(f'mean {MEASURE_NAMES[nd]}')
    ax.grid(alpha=0.3)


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
    p.add_argument('--test-subset', metavar='NAME', help='class-balanced test subset (union over labels)')
    p.add_argument('--no-detectors', action='store_true', help='leave out the base detectors')
    p.add_argument('--no-title', action='store_true')
    args = p.parse_args(argv)

    prefix = f'{args.model}_w{args.window_size}_{args.tag}'
    subsets = (pd.read_csv(os.path.join(OUTPUT_DIR, 'test_subsets', args.test_subset + '.csv'))
               if args.test_subset else None)
    rows = []
    for k in args.ks:
        labels = [m for m in K_LABELS[k]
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
        nd = NDCG_OF[k]
        means = table.groupby('algorithm')[['VUS_PR', nd]].mean()
        base = means.loc[[n for n in means.index if n == 'AvgEns' or
                          (not args.no_detectors and n in {DETECTOR_NAMES[d] for d in detectors})]]
        is_sel = [measure_of(n) is not None for n in means.index]
        single = means[[s and 'avg-top' not in n for s, n in zip(is_sel, means.index)]]
        mixed = means[[s and 'avg-top' in n for s, n in zip(is_sel, means.index)]]
        panel(ax_row[0], pd.concat([single, base]), nd, f'k = {k}: one detector per series ({args.decision})')
        panel(ax_row[1], pd.concat([mixed, base]), nd, f'k = {k}: top-N mix of the selected detectors (avg)')
        print(f'--- k = {k}')
        print(pd.concat([single, mixed]).round(3).to_string())
    n = rows[0][2].series.nunique()
    pool = f'{len(detectors)} detectors'
    set_desc = {'paper': "train set (the selectors' training series, in-sample)", 'test': 'test set'}.get(
        args.set, f'{args.set} set')
    if not args.no_title:
        fig.suptitle(f'Synthetic, {set_desc} ({n} series), {pool}: selectors {prefix}, mean VUS-PR vs mean NDCG@k\n'
                     f'{data_desc(prefix, rows[0][1])}\nBlack edge and dashed line: Pareto front (no other point is '
                     f'better on both measures); grey diamonds: base detectors near the selectors; orange square: AvgEns',
                     fontsize=10, y=1.0, va='bottom')
    fig.tight_layout()
    pool_tag = args.subset or f'd{len(DETECTORS)}'
    stem = os.path.join(REPO_DIR, 'figures', 'model_selection',
                        f'pareto_{args.set}_{pool_tag}_{prefix}_{args.decision}'
                        + (f'_bal-{args.test_subset}' if args.test_subset else ''))
    for ext in ('pdf', 'png'):
        fig.savefig(f'{stem}.{ext}', dpi=300, bbox_inches='tight')
    print(f'Saved {os.path.relpath(stem, REPO_DIR)}.pdf and .png')


if __name__ == '__main__':
    main()
