"""
Boxplots of VUS-PR, NDCG@5 and aVUSi per series, for the three selectors optimised for those measures (one trained on
each label metric) next to the 10 detectors, AvgEns and the Oracle of each measure. Style follows Fig. 1 of the
paper (reproduce_results/plot_figures_for_the_paper.py): grey detectors, orange AvgEns, white Oracle, boxes sorted
by median, white dots = means.

    python 4_model_selection/plot_selection_boxplots.py                       # test set, ConvNet w=32, vote
    python 4_model_selection/plot_selection_boxplots.py --set val --decision mean_prob

Inputs: results/settings_six/model_selection/{metrics,split}.csv and predictions/<model>_w<w>[_<tag>]_<label>.csv
Output: figures/model_selection/boxplots_<set>_<model>_w<w>[_<tag>]_<decision>[_with_ensembles].{pdf,png}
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
from common import DETECTORS, LABEL_METRICS, OUTPUT_DIR, REPO_DIR  # noqa: E402
from evaluate_selection import evaluate  # noqa: E402

MEASURES = list(LABEL_METRICS)
MEASURE_NAMES = {'VUS_PR': 'VUS-PR', 'NDCG': 'NDCG@k', 'AVUSI': 'aVUSi'}
DETECTOR_NAMES = {'hbos': 'HBOS', 'denoising_auto_encoder': 'DAE', 'cblof': 'CBLOF', 'random_black_forest': 'RBF',
                  'auto_encoder': 'AE', 'tran_ad': 'TranAD', 'omni_anomaly': 'OmniAno.', 'mtad_gat': 'MTAD-GAT',
                  'copod': 'COPOD', 'encdec_ad': 'EncDec'}
SELECTOR_NAMES = {m: f'MS-{MEASURE_NAMES[m]}' for m in MEASURES}  # selector trained on label m
SELECTOR_COLORS = {'VUS_PR': '#9467bd', 'NDCG': '#1f77b4', 'AVUSI': '#d62728'}  # as _METRIC_STYLE in the paper script
ENSEMBLE_COLORS = {'VUS_PR': '#cdb5e8', 'NDCG': '#9ecae9', 'AVUSI': '#f4a3a3'}    # lighter tints: top-k mixing
STATIC_COLOR = '#2ca02c'
PALETTE = {**{n: '#CCCCCC' for n in DETECTOR_NAMES.values()}, 'AvgEns': '#FF7133', 'Oracle': 'white',
           **{SELECTOR_NAMES[m]: SELECTOR_COLORS[m] for m in MEASURES}}
MEAN_PROPS = {'marker': 'o', 'markerfacecolor': 'white', 'markeredgecolor': 'black', 'markersize': '4'}


def combination_rows(eval_set, selector_prefix):
    """Top-k mixing (evaluate_combination.py): for each selector the (weighting, k) best on val by its own measure,
    and the static mix (no selector) best on val by aVUSi; only configurations computed on eval_set are considered.
    Returns [(display name, colour, per-series frame)]."""
    summary_path = os.path.join(OUTPUT_DIR, 'combination_summary.csv')
    if not os.path.exists(summary_path):
        return []
    summary = pd.read_csv(summary_path)
    done = summary[summary.set == eval_set][['selector', 'weighting', 'k']]
    val = summary[summary.set == 'val'].merge(done, on=['selector', 'weighting', 'k'])
    out = []

    def load(row):
        return pd.read_csv(os.path.join(OUTPUT_DIR, 'combination', eval_set,
                                        f'{row.selector}__{row.weighting}_k{row.k}.csv'))

    for m in MEASURES:
        g = val[val.selector == f'{selector_prefix}_{m}']
        if g.empty:
            continue
        best = g.sort_values([m, 'k'], ascending=[False, True]).iloc[0]
        name = f'{SELECTOR_NAMES[m]} top-{best.k}'
        PALETTE[name] = ENSEMBLE_COLORS[m]
        out.append((name, load(best)))
    g = val[val.selector.str.startswith('static_')]
    if not g.empty:
        best = g.sort_values(['AVUSI', 'k'], ascending=[False, True]).iloc[0]
        df = load(best)
        used = [DETECTOR_NAMES[c[2:]] for c in df.columns if c.startswith('w_') and df[c].iloc[0] > 0]
        name = 'Static ' + '+'.join(used)
        PALETTE[name] = STATIC_COLOR
        out.append((name, df))
    return out


def long_table(eval_set, selector_prefix, decision, with_combination=True):
    """series, algorithm (display name), VUS_PR, NDCG, AVUSI on one set; Oracle is per measure (max over detectors)."""
    metrics = pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics.csv'))
    split = pd.read_csv(os.path.join(OUTPUT_DIR, 'split.csv'))
    metrics = metrics[metrics.set == eval_set]
    base = metrics[metrics.algorithm.isin(DETECTORS + ['avg_ens'])].copy()
    base['algorithm'] = base.algorithm.map({**DETECTOR_NAMES, 'avg_ens': 'AvgEns'})
    oracle = metrics[metrics.algorithm.isin(DETECTORS)].groupby('series', as_index=False)[MEASURES].max()
    frames = [base[['series', 'algorithm', *MEASURES]], oracle.assign(algorithm='Oracle')]
    for m in MEASURES:
        name = f'{selector_prefix}_{m}'
        path = os.path.join(OUTPUT_DIR, 'predictions', name + '.csv')
        if not os.path.exists(path):
            raise FileNotFoundError(f'{path}: train it with train_deep.py first')
        preds = pd.read_csv(path)
        chosen = evaluate(name, preds[preds.set == eval_set], metrics, split)
        chosen = chosen[chosen.decision == decision]
        frames.append(chosen[['series', *MEASURES]].assign(algorithm=SELECTOR_NAMES[m]))
    if with_combination:
        for name, df in combination_rows(eval_set, selector_prefix):
            frames.append(df[['series', *MEASURES]].assign(algorithm=name))
    out = pd.concat(frames, ignore_index=True)
    n = out.groupby('algorithm').series.nunique()
    assert n.nunique() == 1, f'algorithms cover different series: {n.to_dict()}'
    return out


def plot(table, title, save_stem):
    n_rows = table.algorithm.nunique()
    fig, axes = plt.subplots(1, 3, figsize=(19, 0.48 * n_rows + 1), sharey=False)
    for ax, m in zip(axes, MEASURES):
        order = table.groupby('algorithm')[m].median().sort_values(ascending=False).index
        sns.boxplot(data=table, x=m, y='algorithm', hue='algorithm', order=order, palette=PALETTE, dodge=False,
                    showfliers=False, showmeans=True, meanprops=MEAN_PROPS, ax=ax, legend=False)
        for label in ax.get_yticklabels():
            text = label.get_text()
            label.set_fontsize(14)
            special = text.startswith(('MS-', 'Static ')) or text in ('AvgEns', 'Oracle')
            if special:
                label.set_weight('bold')
            if text in SELECTOR_NAMES.values() or text == 'AvgEns' or text.startswith('Static '):
                label.set_color(PALETTE[text])
            elif text.startswith('MS-'):  # top-k mixing: same hue as its selector, darker than the box tint
                label.set_color(SELECTOR_COLORS[next(m for m in MEASURES if text.startswith(SELECTOR_NAMES[m] + ' '))])
        ax.set_xlabel(MEASURE_NAMES[m], fontsize=16)
        ax.set_ylabel('')
        ax.set_xlim(0, 1)
        ax.grid(axis='x', alpha=0.3)
    axes[0].set_ylabel('Detector / ensemble / selector', fontsize=14)
    fig.suptitle(title, fontsize=15)
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_stem), exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{save_stem}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--set', choices=['val', 'test'], default='test')
    p.add_argument('--model', default='convnet')
    p.add_argument('--window-size', type=int, default=32)
    p.add_argument('--tag', default='sqrtw-lr1e-3', help="'' for the untagged run")
    p.add_argument('--decision', choices=['vote', 'mean_prob'], default='vote')
    p.add_argument('--no-combination', action='store_true', help='leave out the top-k mixing and static rows')
    args = p.parse_args(argv)

    prefix = f'{args.model}_w{args.window_size}{"_" + args.tag if args.tag else ""}'
    table = long_table(args.set, prefix, args.decision, with_combination=not args.no_combination)
    n = table.series.nunique()
    title = (f'Synthetic, {args.set} set ({n} series): selectors {prefix} trained on each measure (MS-<measure>: '
             f'one detector, {args.decision}; MS-<measure> top-k: mix of the k highest-ranked detectors)')
    suffix = '' if args.no_combination else '_with_ensembles'
    stem = os.path.join(REPO_DIR, 'figures', 'model_selection',
                        f'boxplots_{args.set}_{prefix}_{args.decision}{suffix}')
    plot(table, title, stem)
    means = table.groupby('algorithm')[MEASURES].mean().sort_values('AVUSI', ascending=False)
    print(means.rename(columns=MEASURE_NAMES).round(3).to_string())
    print(f'Saved {os.path.relpath(stem, REPO_DIR)}.pdf and .png')


if __name__ == '__main__':
    main()
