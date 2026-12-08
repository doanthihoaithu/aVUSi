"""
Boxplots of VUS-PR, NDCG@5 and aVUSi per series, for the three selectors optimised for those measures (one trained on
each label metric) next to the 10 detectors, AvgEns and the Oracle of each measure. Style follows Fig. 1 of the
paper (reproduce_results/plot_figures_for_the_paper.py): grey detectors, orange AvgEns, white Oracle, boxes sorted
by median, white dots = means.

    python 4_model_selection/plot_selection_boxplots.py                       # test set, ConvNet w=32, vote
    python 4_model_selection/plot_selection_boxplots.py --set val --decision mean_prob
    python 4_model_selection/plot_selection_boxplots.py --families ConvNet=convnet_w32_sqrtw-lr1e-3 \
        ROCKET=rocket_w32_sqrtw-wd1e-2                          # several selector families in one figure (hatched 2nd)

Inputs: results/settings_six/model_selection/{metrics,split}.csv and predictions/<model>_w<w>[_<tag>]_<label>.csv
Output: figures/model_selection/boxplots_<set>_<prefix or families>_<decision>[_with_ensembles].{pdf,png}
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
ENSEMBLE_COLORS = {  # top-k mixing: light tint for `average` weights, medium tint for `vote` weights
    'average': {'VUS_PR': '#cdb5e8', 'NDCG': '#9ecae9', 'AVUSI': '#f4a3a3'},
    'vote': {'VUS_PR': '#ad88d4', 'NDCG': '#5fa2d6', 'AVUSI': '#e8676a'},
}
WEIGHTING_NAMES = {'average': 'avg', 'vote': 'vote'}
STATIC_COLOR = '#2ca02c'
PALETTE = {**{n: '#CCCCCC' for n in DETECTOR_NAMES.values()}, 'AvgEns': '#FF7133', 'Oracle': 'white',
           **{SELECTOR_NAMES[m]: SELECTOR_COLORS[m] for m in MEASURES}}
MEAN_PROPS = {'marker': 'o', 'markerfacecolor': 'white', 'markeredgecolor': 'black', 'markersize': '4'}
HATCHES = ['', '///', '...', 'xx']  # per selector family, in the order given
HATCH_OF = {}  # display name -> hatch


def measure_of(name):
    """Label metric of a selector row ('[<family> ]MS-<measure>[ top-k]'), or None."""
    return next((m for m in MEASURES if SELECTOR_NAMES[m] in name.split()), None)


def combination_rows(eval_set, selector_prefix, family='', static=True, weightings=('average', 'vote')):
    """Top-k mixing (evaluate_combination.py): for each selector and each weighting mechanism the k best on val by the
    selector's own measure, and the static mix (no selector) best on val by aVUSi; only configurations computed on
    eval_set are considered. Returns [(display name, per-series frame)]."""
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
        for wt in weightings:
            g = val[(val.selector == f'{selector_prefix}_{m}') & (val.weighting == wt)]
            if g.empty:
                continue
            # ties -> larger k (with vote weights k = 2 and k = 3 are often identical)
            best = g.sort_values([m, 'k'], ascending=[False, False]).iloc[0]
            name = f'{family}{SELECTOR_NAMES[m]} {WEIGHTING_NAMES[wt]} top-{best.k}'
            PALETTE[name] = ENSEMBLE_COLORS[wt][m]
            out.append((name, load(best)))
    g = val[val.selector.str.startswith('static_')]
    if static and not g.empty:
        best = g.sort_values(['AVUSI', 'k'], ascending=[False, True]).iloc[0]
        df = load(best)
        used = [DETECTOR_NAMES[c[2:]] for c in df.columns if c.startswith('w_') and df[c].iloc[0] > 0]
        name = 'Static ' + '+'.join(used)
        PALETTE[name] = STATIC_COLOR
        out.append((name, df))
    return out


def long_table(eval_set, families, decision, with_combination=True, weightings=('average', 'vote')):
    """series, algorithm (display name), VUS_PR, NDCG, AVUSI on one set; Oracle is per measure (max over detectors).
    families: [(display prefix, selector prefix)]; the display prefix is '' when there is one family."""
    metrics = pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics.csv'))
    split = pd.read_csv(os.path.join(OUTPUT_DIR, 'split.csv'))
    metrics = metrics[metrics.set == eval_set]
    base = metrics[metrics.algorithm.isin(DETECTORS + ['avg_ens'])].copy()
    base['algorithm'] = base.algorithm.map({**DETECTOR_NAMES, 'avg_ens': 'AvgEns'})
    oracle = metrics[metrics.algorithm.isin(DETECTORS)].groupby('series', as_index=False)[MEASURES].max()
    frames = [base[['series', 'algorithm', *MEASURES]], oracle.assign(algorithm='Oracle')]
    for i, (family, selector_prefix) in enumerate(families):
        for m in MEASURES:
            name = f'{selector_prefix}_{m}'
            path = os.path.join(OUTPUT_DIR, 'predictions', name + '.csv')
            if not os.path.exists(path):
                raise FileNotFoundError(f'{path}: train it with train_deep.py / train_rocket.py first')
            preds = pd.read_csv(path)
            chosen = evaluate(name, preds[preds.set == eval_set], metrics, split)
            chosen = chosen[chosen.decision == decision]
            display = family + SELECTOR_NAMES[m]
            PALETTE[display] = SELECTOR_COLORS[m]
            HATCH_OF[display] = HATCHES[i]
            frames.append(chosen[['series', *MEASURES]].assign(algorithm=display))
        if with_combination:
            for name, df in combination_rows(eval_set, selector_prefix, family, static=(i == 0),
                                             weightings=weightings):
                HATCH_OF.setdefault(name, HATCHES[i] if measure_of(name) else '')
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
        for patch in ax.patches:  # hatch by row: the box's vertical centre is its position in `order`
            row = int(round(patch.get_path().vertices[:, 1].mean()))
            if 0 <= row < len(order) and HATCH_OF.get(order[row]):
                patch.set_hatch(HATCH_OF[order[row]])
                patch.set_edgecolor('#333333')
        for label in ax.get_yticklabels():
            text = label.get_text()
            label.set_fontsize(14)
            if measure_of(text) or text.startswith('Static ') or text in ('AvgEns', 'Oracle'):
                label.set_weight('bold')
            if measure_of(text):  # selectors and their top-k mixing: the selector's colour
                label.set_color(SELECTOR_COLORS[measure_of(text)])
            elif text == 'AvgEns' or text.startswith('Static '):
                label.set_color(PALETTE[text])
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
    p.add_argument('--weightings', nargs='+', choices=['average', 'vote'], default=['average', 'vote'],
                   help='top-k weighting mechanisms to show (each with its best k on val)')
    p.add_argument('--families', nargs='+', metavar='NAME=PREFIX',
                   help='several selector families, e.g. ConvNet=convnet_w32_sqrtw-lr1e-3 (overrides --model/--tag)')
    args = p.parse_args(argv)

    if args.families:
        families = [tuple(f.split('=', 1)) for f in args.families]
        families = [(name + ' ', prefix) for name, prefix in families]
        prefix = '_vs_'.join(name.strip() for name, _ in families)
        selectors = ', '.join(f'{n.strip()} = {p}' + (' (hatched)' if i else '') for i, (n, p) in enumerate(families))
    else:
        prefix = f'{args.model}_w{args.window_size}{"_" + args.tag if args.tag else ""}'
        families, selectors = [('', prefix)], prefix
    table = long_table(args.set, families, args.decision, with_combination=not args.no_combination,
                       weightings=args.weightings)
    n = table.series.nunique()
    title = (f'Synthetic, {args.set} set ({n} series): selectors {selectors} trained on each measure\n(MS-<measure>: '
             f'one detector, {args.decision}; MS-<measure> avg|vote top-k: mix of the k detectors with the highest mean '
             f'probability | vote share)')
    suffix = '' if args.no_combination else '_with_ensembles'
    stem = os.path.join(REPO_DIR, 'figures', 'model_selection',
                        f'boxplots_{args.set}_{prefix}_{args.decision}{suffix}')
    plot(table, title, stem)
    means = table.groupby('algorithm')[MEASURES].mean().sort_values('AVUSI', ascending=False)
    print(means.rename(columns=MEASURE_NAMES).round(3).to_string())
    print(f'Saved {os.path.relpath(stem, REPO_DIR)}.pdf and .png')


if __name__ == '__main__':
    main()
