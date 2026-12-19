"""
Label distribution of a detector pool as pie charts, one figure: VUS-PR and, for every (k, w) of the grid
(k = 1..5, w = 0, 2, 4, 6, 8, 10), NDCG@k, aVUSi@k (M = 50), AddC@k and HarC@k. Label of a series = the detector of
the pool with the highest value (ties to the first in common.DETECTORS, as build_labels.py). A (k, w) whose values
are not available for every (series, detector) of the set is left empty.

Sources: metrics_ndcg_kw.csv (VUS-PR, NDCG, AddC, HarC; build_ndcg_kw.py); aVUSi from metrics.csv, the paper's
results.csv (paper series) and the recompute runs (k2w0, k2, avusi-kw and their -non-paper versions) when present.

    python 4_model_selection/plot_label_pies.py                       # paper series, pool without TranAD, RBF, MTAD-GAT
    python 4_model_selection/plot_label_pies.py --set test --exclude  # test series, all 10 detectors
    python 4_model_selection/plot_label_pies.py --manuscript          # appendix figure of the manuscript: the pool
        # (without --exclude), rows = train (paper) and test series, columns = VUS-PR, NDCG@k, aVUSi@k, AddC@k, HarC@k
        # at one (k, w) (--k 1 --w 0 by default), no title; saved in figures/model_selection/manuscript/ and copied to
        # the manuscript project (as plot_selection_boxplots.py --for-manuscript)

Output: figures/model_selection/label_pies_<set>_<pool>_k1-5w0-10.{pdf,png}
        --manuscript: figures/model_selection/manuscript/label_pies_<pool>_train-test_k<k>w<w>.{pdf,png}
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_ndcg_kw import DEFAULT_EXCLUDE, KS, SETS, WS  # noqa: E402
from common import (DEFAULT_M, DETECTORS, EXTRA_PAPER_METRICS, OUTPUT_DIR, RECOMPUTED_DIR, REPO_DIR,  # noqa: E402
                    VUS_L, VUS_PR, avusi_name, ndcg_name)
from metrics.plot_style import DETECTOR_COLORS, DETECTOR_LABELS  # noqa: E402
from plot_ndcg_vs_k import GRID_TAG, save  # noqa: E402

KINDS = {'NDCG': 'NDCG@k', 'AVUSI': f'aVUSi@k (M={DEFAULT_M})', 'ADDC': 'AddC@k', 'HARC': 'HarC@k'}
AVUSI_RUNS = ['k2w0', 'k2w0-non-paper', 'k2-non-paper', 'avusi-kw', 'avusi-kw-non-paper']


def column(kind, k, w):
    return {'NDCG': ndcg_name(k, w), 'AVUSI': avusi_name(k, w), 'ADDC': f'ADDC-k{k}-w{w}-L{VUS_L}',
            'HARC': f'HARC-k{k}-w{w}-L{VUS_L}'}[kind]


def load_table():
    """metrics_ndcg_kw.csv plus every aVUSi@k (M = 50, L = 64) column of the grid found in the sources."""
    table = pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics_ndcg_kw.csv'))
    wanted = [avusi_name(k, w) for k in KS for w in WS]
    sources = [pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics.csv'))]
    for path in [EXTRA_PAPER_METRICS, *[os.path.join(RECOMPUTED_DIR, r, 'results.csv') for r in AVUSI_RUNS]]:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df['series'] = df.test_batch_id.str.replace(r'\.out$', '', regex=True)
            sources.append(df)
    avusi = None
    for df in sources:  # first value found wins; the sources agree to 1e-8 where they overlap
        cols = [c for c in wanted if c in df]
        if not cols:
            continue
        part = df[['series', 'algorithm', *cols]].drop_duplicates(['series', 'algorithm']).set_index(
            ['series', 'algorithm'])
        avusi = part if avusi is None else avusi.combine_first(part)
    return table.merge(avusi.reset_index(), on=['series', 'algorithm'], how='left')


def label_shares(sub, col, pool):
    """Share of series per label detector (pool order), or None if a value of the pool is missing."""
    if col not in sub:
        return None
    wide = sub.pivot(index='series', columns='algorithm', values=col).reindex(columns=pool)
    if wide.isna().any().any():
        return None
    return wide.idxmax(axis=1).value_counts(normalize=True).reindex(pool, fill_value=0.0)


def draw_pie(ax, shares, pool, min_pct=15, fontsize=6.5):
    ax.set_aspect('equal')
    if shares is None:
        ax.text(0.5, 0.5, 'not\ncomputed', ha='center', va='center', fontsize=7, color='#aaaaaa',
                transform=ax.transAxes)
        ax.axis('off')
        return
    vals = shares[shares > 0]
    ax.pie(vals.values, colors=[DETECTOR_COLORS[d] for d in vals.index], startangle=90, counterclock=False,
           wedgeprops=dict(linewidth=0.4, edgecolor='white'),
           autopct=lambda p: f'{p:.0f}' if p >= min_pct else '', pctdistance=0.62,
           textprops=dict(fontsize=fontsize, color='white', fontweight='bold'))


def plot_manuscript(table, args, pool, pool_name):
    """Rows: the selectors' training series (paper) and the test series; columns: the five label measures at one
    (k, w), for the pool; no title."""
    from plot_selection_boxplots import copy_to_manuscript  # noqa: E402  (heavy imports only here)
    k, w = args.k, args.w
    columns = [(VUS_PR, 'VUS-PR'), (column('NDCG', k, w), f'NDCG@{k}'), (column('AVUSI', k, w), f'aVUSi@{k}'),
               (column('ADDC', k, w), f'AddC@{k}'), (column('HARC', k, w), f'HarC@{k}')]
    rows = []
    for set_name in ('paper', 'test'):
        sub = table[table.set.isin(SETS[set_name]) & table.algorithm.isin(pool)]
        rows.append((sub, f'{"Train" if set_name == "paper" else "Test"} ({sub.series.nunique()} series)'))
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(2.1 * len(columns), 2.2 * len(rows) + 0.7))
    for i, (sub, row_name) in enumerate(rows):
        for j, (col, name) in enumerate(columns):
            shares = label_shares(sub, col, pool)
            if shares is None:
                raise SystemExit(f'{col}: missing values for {row_name}')
            draw_pie(axes[i, j], shares, pool, min_pct=8, fontsize=9)
            if i == 0:
                axes[i, j].set_title(name, fontsize=13)
        axes[i, 0].text(-0.12, 0.5, row_name, transform=axes[i, 0].transAxes, ha='right', va='center',
                        rotation=90, fontsize=11)
    fig.legend(handles=[Patch(color=DETECTOR_COLORS[d], label=DETECTOR_LABELS[d]) for d in pool],
               loc='lower center', ncol=len(pool), frameon=False, fontsize=11, handlelength=1.2,
               columnspacing=1.0, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.92, bottom=0.1, wspace=0.05, hspace=0.05)
    stem = os.path.join(REPO_DIR, 'figures', 'model_selection', 'manuscript', f'label_pies_{pool_name}_train-test_k{k}w{w}')
    save(fig, stem)
    dest = copy_to_manuscript(stem)
    print(f'Copied to {os.path.relpath(dest, REPO_DIR)}' if dest else 'manuscript project not found, not copied')
    for sub, row_name in rows:
        print(row_name, '(% of series)')
        print((100 * pd.DataFrame({name: label_shares(sub, col, pool) for col, name in columns})).round(1).to_string())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--set', choices=sorted(SETS), default='paper')
    p.add_argument('--exclude', nargs='*', default=DEFAULT_EXCLUDE, choices=DETECTORS,
                   help='detectors left out (default: TranAD, RBF, MTAD-GAT; none: all 10)')
    p.add_argument('--pool-name', help='name of the pool in the file name (default: d<number of detectors>)')
    p.add_argument('--manuscript', action='store_true',
                   help='appendix figure: the pool on the train and test series, five measures at --k, --w, no title')
    p.add_argument('--k', type=int, default=1, choices=KS, help='with --manuscript (default 1)')
    p.add_argument('--w', type=int, default=0, choices=WS, help='with --manuscript (default 0)')
    args = p.parse_args(argv)

    pool = [d for d in DETECTORS if d not in args.exclude]
    pool_name = args.pool_name or f'd{len(pool)}'
    table = load_table()
    if args.manuscript:
        return plot_manuscript(table, args, pool, pool_name)
    sub = table[table.set.isin(SETS[args.set]) & table.algorithm.isin(pool)]
    n_series = sub.series.nunique()

    fig = plt.figure(figsize=(13, 14))
    top, bottom = fig.subfigures(2, 1, height_ratios=[0.1, 1], hspace=0)
    head = top.subplots(1, 2, gridspec_kw=dict(width_ratios=[0.25, 1]))
    draw_pie(head[0], label_shares(sub, VUS_PR, pool), pool)
    head[0].set_title(f'VUS-PR (L={VUS_L}), no k, w', fontsize=9)
    head[1].axis('off')
    head[1].legend(handles=[Patch(color=DETECTOR_COLORS[d], label=DETECTOR_LABELS[d]) for d in pool],
                   loc='center left', ncol=(len(pool) + 1) // 2, frameon=False, fontsize=10,
                   title='label detector (numbers: % of series, shown from 15%)', title_fontsize=9)
    blocks = bottom.subfigures(2, 2, wspace=0.03, hspace=0.03)
    for block, (kind, title) in zip(blocks.flat, KINDS.items()):
        axes = block.subplots(len(KS), len(WS))
        for i, k in enumerate(KS):
            for j, w in enumerate(WS):
                draw_pie(axes[i, j], label_shares(sub, column(kind, k, w), pool), pool)
                if i == 0:
                    axes[i, j].set_title(f'w={w}', fontsize=8.5)
            axes[i, 0].text(-0.15, 0.5, f'k={k}', transform=axes[i, 0].transAxes, ha='right', va='center',
                            fontsize=8.5)
        block.suptitle(title, fontsize=11, fontweight='bold')
    fig.suptitle(f'Synthetic, {args.set} set ({n_series} series): label distribution of {len(pool)} base detectors '
                 f'per measure and (k, w)', fontsize=12, y=1.035)
    save(fig, os.path.join(REPO_DIR, 'figures', 'model_selection', f'label_pies_{args.set}_{pool_name}_{GRID_TAG}'))


if __name__ == '__main__':
    main()
