"""
How much the DCM smoothing window w changes the per-series label under NDCG@k: the share of series whose best detector
(highest NDCG@k in the pool; ties to the first in common.DETECTORS, as build_labels.py) differs from its label at a
reference w, for every w of the grid and every k. From metrics_ndcg_kw.csv (build_ndcg_kw.py).

Two panels: reference w = 0 (no smoothing) and reference w = 10 (the default); one line per k.

    python 4_model_selection/plot_label_change_vs_w.py                  # paper series, pool without TranAD, RBF, MTAD-GAT
    python 4_model_selection/plot_label_change_vs_w.py --set test --exclude    # test series, all 10 detectors

Output: figures/model_selection/label_change_vs_w_<set>_<pool>_k1-5w0-10.{pdf,png} and a .csv with the shares
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_ndcg_kw import DEFAULT_EXCLUDE, KS, SETS, WS  # noqa: E402
from common import DETECTORS, OUTPUT_DIR, REPO_DIR, ndcg_name  # noqa: E402
from plot_ndcg_vs_k import GRID_TAG, save  # noqa: E402

REFERENCES = (0, 10)
K_COLORS = dict(zip(KS, plt.get_cmap('viridis')([0.0, 0.25, 0.5, 0.72, 0.9])))  # k is ordinal: sequential colours
K_MARKERS = dict(zip(KS, ['o', 's', '^', 'D', 'v']))


def labels(eval_set, pool):
    """Best detector per (series, k, w): DataFrame indexed by series, columns (k, w)."""
    df = pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics_ndcg_kw.csv'))
    df = df[df.set.isin(SETS[eval_set]) & df.algorithm.isin(pool)]
    out = {}
    for k in KS:
        for w in WS:
            wide = df.pivot(index='series', columns='algorithm', values=ndcg_name(k, w))[pool]  # column order = ties
            out[(k, w)] = wide.idxmax(axis=1)
    return pd.DataFrame(out)


def change_shares(lab):
    rows = [{'reference_w': ref, 'k': k, 'w': w, 'share_changed': (lab[(k, w)] != lab[(k, ref)]).mean()}
            for ref in REFERENCES for k in KS for w in WS]
    return pd.DataFrame(rows)


def plot(shares, title, stem):
    fig, axes = plt.subplots(1, len(REFERENCES), figsize=(5.2 * len(REFERENCES), 3.8), sharey=True)
    for ax, ref in zip(axes, REFERENCES):
        sub = shares[shares.reference_w == ref]
        for k in KS:
            s = sub[sub.k == k]
            ax.plot(s.w, 100 * s.share_changed, color=K_COLORS[k], marker=K_MARKERS[k], ms=5, lw=1.6, label=f'k = {k}')
        ax.set_title(f'reference: label at w = {ref}' + (' (no smoothing)' if ref == 0 else ' (default)'), fontsize=11)
        ax.set_xticks(list(WS))
        ax.set_xlabel('DCM smoothing window w')
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('series whose best detector\nunder NDCG@k changes (%)')
    axes[-1].legend(title='NDCG@k', loc='upper left', bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=10)
    fig.suptitle(title, fontsize=11)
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
    lab = labels(args.set, pool)
    shares = change_shares(lab)
    stem = os.path.join(REPO_DIR, 'figures', 'model_selection', f'label_change_vs_w_{args.set}_{pool_name}_{GRID_TAG}')
    shares.to_csv(f'{stem}.csv', index=False)
    print(shares.pivot_table(index=['reference_w', 'k'], columns='w', values='share_changed').mul(100).round(1)
          .to_string())
    plot(shares, f'Synthetic, {args.set} set ({len(lab)} series), {len(pool)} base detectors: '
                 f'label changes with the DCM smoothing window w', stem)


if __name__ == '__main__':
    main()
