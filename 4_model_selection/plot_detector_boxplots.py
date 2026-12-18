"""
Boxplots of the base detectors of a detector pool and the Oracle over that pool (the best of its detectors per series,
under the measure of each panel), one panel per measure: VUS-PR, NDCG@k, aVUSi@k, AddC@k, HarC@k. No selectors: the
figure shows what a selector restricted to the pool could reach. Style as plot_selection_boxplots.py (grey detectors,
white Oracle, boxes sorted by median, white dots = means).

    python 4_model_selection/plot_detector_boxplots.py                         # test set, k = 5, pool without
                                                                               # TranAD, RBF, MTAD-GAT
    python 4_model_selection/plot_detector_boxplots.py --set paper --k 1 --w 0
    python 4_model_selection/plot_detector_boxplots.py --exclude tran_ad random_black_forest --pool-name d8

Input: results/settings_six/model_selection/metrics.csv
Output: figures/model_selection/boxplots_detectors_<set>_<pool>_k<k>w<w>.{pdf,png}
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DEFAULT_W, DETECTORS, OUTPUT_DIR, REPO_DIR, SET_MEMBERS, VUS_PR,  # noqa: E402
                    display_name, with_derived_labels)
from plot_selection_boxplots import DETECTOR_NAMES, KW_LABELS, MEAN_PROPS, PALETTE  # noqa: E402

DEFAULT_EXCLUDE = ['tran_ad', 'random_black_forest', 'mtad_gat']


def long_table(eval_set, detectors, measures):
    """One row per (series, algorithm) for the detectors of the pool and the Oracle over them."""
    df = pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics.csv'))
    df = with_derived_labels(df[df.set.isin(SET_MEMBERS[eval_set]) & df.algorithm.isin(detectors)])
    oracle = df.groupby('series')[measures].max().reset_index().assign(algorithm='Oracle')
    df = df.assign(algorithm=df.algorithm.map(DETECTOR_NAMES))[['series', 'algorithm', *measures]]
    return pd.concat([df, oracle], ignore_index=True)


def measure_label(m):
    """Axis label: the measure with its parameters; AddC / HarC also say what they are."""
    name = display_name(m)
    if m.startswith('ADDC'):
        return f'{name}\n(mean of VUS-PR, NDCG)'
    if m.startswith('HARC'):
        return f'{name}\n(harm. mean of VUS-PR, NDCG)'
    return name


def plot(table, measures, title, save_stem):
    n_rows = table.algorithm.nunique()
    fig, axes = plt.subplots(1, len(measures), figsize=(0.42 * n_rows * len(measures) + 1, 4.2), squeeze=False)
    for ax, m in zip(axes[0], measures):
        order = table.groupby('algorithm')[m].median().sort_values(ascending=False).index
        sns.boxplot(data=table, x='algorithm', y=m, hue='algorithm', order=order, palette=PALETTE, dodge=False,
                    showfliers=False, showmeans=True, meanprops=MEAN_PROPS, ax=ax, legend=False)
        for label in ax.get_xticklabels():
            label.set_fontsize(11)
            if label.get_text() == 'Oracle':
                label.set_weight('bold')
        plt.setp(ax.get_xticklabels(), rotation=60, ha='right', rotation_mode='anchor')
        ax.set_title(measure_label(m), fontsize=11)
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.set_ylim(0, 1)
        ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    if title:
        fig.suptitle(title, fontsize=10, y=1.0, va='bottom')
    os.makedirs(os.path.dirname(save_stem), exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{save_stem}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--set', choices=sorted(SET_MEMBERS), default='test')
    p.add_argument('--k', type=int, choices=[5, 1], default=5, help='cutoff of NDCG@k / aVUSi@k / AddC@k / HarC@k')
    p.add_argument('--w', type=int, choices=[DEFAULT_W, 0], default=DEFAULT_W, help='DCM smoothing window')
    p.add_argument('--exclude', nargs='*', default=DEFAULT_EXCLUDE, choices=DETECTORS,
                   help='detectors left out of the pool (default: TranAD, RBF, MTAD-GAT)')
    p.add_argument('--pool-name', help='name of the pool in the file name (default: d<number of detectors>)')
    p.add_argument('--no-title', action='store_true')
    args = p.parse_args(argv)

    detectors = [d for d in DETECTORS if d not in args.exclude]
    pool = args.pool_name or f'd{len(detectors)}'
    measures = KW_LABELS[(args.k, args.w)]  # VUS-PR, NDCG@k, aVUSi@k, AddC@k, HarC@k at this (k, w)
    table = long_table(args.set, detectors, measures)
    n_series = table.series.nunique()
    excluded = ', '.join(DETECTOR_NAMES[d] for d in args.exclude) or 'none'
    title = (f'Synthetic, {args.set} set ({n_series} series): the {len(detectors)} base detectors without {excluded}, '
             f'and the Oracle over them (best of the {len(detectors)} per series under the measure of each panel)\n'
             f'Boxes sorted by median; white dots: means')
    stem = os.path.join(REPO_DIR, 'figures', 'model_selection',
                        f'boxplots_detectors_{args.set}_{pool}_k{args.k}w{args.w}')
    plot(table, measures, None if args.no_title else title, stem)
    means = table.groupby('algorithm')[measures].mean().sort_values(VUS_PR, ascending=False)
    print(means.round(3).to_string())
    print(f'Saved {os.path.relpath(stem, REPO_DIR)}.pdf and .png')


if __name__ == '__main__':
    main()
