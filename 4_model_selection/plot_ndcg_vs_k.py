"""
Mean NDCG@k of each base detector as a function of k (1..5), for every DCM smoothing window w of the grid
(0, 2, 4, 6, 8, 10), from metrics_ndcg_kw.csv (build_ndcg_kw.py). Two figures:

    separated: one subplot per w, one line per detector
    combined:  every line in one axes; the colour gives the detector, the marker gives w

    python 4_model_selection/plot_ndcg_vs_k.py                     # paper series, pool without TranAD, RBF, MTAD-GAT
    python 4_model_selection/plot_ndcg_vs_k.py --set test
    python 4_model_selection/plot_ndcg_vs_k.py --exclude           # all 10 detectors

Output: figures/model_selection/ndcg_vs_k_{separated,combined}_<set>_<pool>_k1-5w0-10.{pdf,png}
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_ndcg_kw import DEFAULT_EXCLUDE, KS, SETS, WS  # noqa: E402
from common import DETECTORS, OUTPUT_DIR, REPO_DIR, ndcg_name  # noqa: E402
from metrics.plot_style import DETECTOR_COLORS  # noqa: E402
from plot_selection_boxplots import DETECTOR_NAMES  # noqa: E402

# DETECTOR_COLORS: the shared palette (metrics/plot_style.py, AGENTS.md); one marker per w
W_MARKERS = dict(zip(WS, ['o', 's', '^', 'D', 'v', 'P']))
GRID_TAG = f'k{min(KS)}-{max(KS)}w{min(WS)}-{max(WS)}'  # k and w of the grid, in the file names


def mean_ndcg(eval_set, pool):
    """Mean NDCG per (detector, k, w) over the series of the set: index detector, columns (k, w)."""
    df = pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics_ndcg_kw.csv'))
    df = df[df.set.isin(SETS[eval_set]) & df.algorithm.isin(pool)]
    means = df.groupby('algorithm')[[ndcg_name(k, w) for k in KS for w in WS]].mean()
    return means.reindex(pool), df.series.nunique()


def save(fig, stem):
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{stem}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {os.path.relpath(stem, REPO_DIR)}.pdf and .png')


def detector_handles(pool):
    return [Line2D([], [], color=DETECTOR_COLORS[d], lw=2, label=DETECTOR_NAMES[d]) for d in pool]


def plot_separated(means, pool, title, stem):
    n_cols = 3
    n_rows = -(-len(WS) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.2 * n_rows), sharex=True, sharey=True,
                             squeeze=False)
    for ax, w in zip(axes.flat, WS):
        for d in pool:
            ax.plot(list(KS), [means.loc[d, ndcg_name(k, w)] for k in KS], color=DETECTOR_COLORS[d],
                    marker=W_MARKERS[w], ms=5, lw=1.6)
        ax.set_title(f'w = {w}' + (' (no smoothing)' if w == 0 else ''), fontsize=11)
        ax.set_xticks(list(KS))
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel('k')
    for ax in axes[:, 0]:
        ax.set_ylabel('mean NDCG@k')
    for ax in list(axes.flat)[len(WS):]:
        ax.axis('off')
    fig.legend(handles=detector_handles(pool), loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=len(pool),
               frameon=False, fontsize=10)
    fig.tight_layout()
    fig.suptitle(title, fontsize=11, y=1.0, va='bottom')
    save(fig, stem)


def plot_combined(means, pool, title, stem):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for d in pool:
        for w in WS:
            ax.plot(list(KS), [means.loc[d, ndcg_name(k, w)] for k in KS], color=DETECTOR_COLORS[d],
                    marker=W_MARKERS[w], ms=5, lw=1.2, alpha=0.85)
    ax.set_xticks(list(KS))
    ax.set_xlabel('k')
    ax.set_ylabel('mean NDCG@k')
    ax.grid(alpha=0.3)
    leg = ax.legend(handles=detector_handles(pool), title='detector', loc='upper left', bbox_to_anchor=(1.01, 1.0),
                    frameon=False, fontsize=10)
    ax.add_artist(leg)
    w_handles = [Line2D([], [], color='#555555', marker=W_MARKERS[w], lw=0, ms=6, label=f'w = {w}') for w in WS]
    ax.legend(handles=w_handles, title='smoothing window', loc='lower left', bbox_to_anchor=(1.01, 0.0),
              frameon=False, fontsize=10)
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    save(fig, stem)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--set', choices=sorted(SETS), default='paper')
    p.add_argument('--exclude', nargs='*', default=DEFAULT_EXCLUDE, choices=DETECTORS,
                   help='detectors left out (default: TranAD, RBF, MTAD-GAT; none: all 10)')
    p.add_argument('--pool-name', help='name of the pool in the file name (default: d<number of detectors>)')
    args = p.parse_args(argv)

    pool = [d for d in DETECTORS if d not in args.exclude]
    pool_name = args.pool_name or f'd{len(pool)}'
    means, n_series = mean_ndcg(args.set, pool)
    print(means.round(3).to_string())
    title = f'Synthetic, {args.set} set ({n_series} series): mean NDCG@k of each base detector vs k'
    out = os.path.join(REPO_DIR, 'figures', 'model_selection')
    plot_separated(means, pool, title + ', one panel per DCM smoothing window w',
                   os.path.join(out, f'ndcg_vs_k_separated_{args.set}_{pool_name}_{GRID_TAG}'))
    plot_combined(means, pool, title + '\ncolour: detector; marker: DCM smoothing window w',
                  os.path.join(out, f'ndcg_vs_k_combined_{args.set}_{pool_name}_{GRID_TAG}'))


if __name__ == '__main__':
    main()
