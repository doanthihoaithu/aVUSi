"""
Effect of DCM smoothing on the ensembles: NDCG@k and aVUSi@k with the default smoothing (w = 10) next to the same
measures without smoothing (w = 0), per series, for AvgEns and the top-N mixes of the selectors (avg-topN). VUS-PR does
not use the DCM and is unchanged. Inputs: the combination files with the w = 0 columns
(evaluate_combination.py --no-smoothing).

    python 4_model_selection/plot_smoothing_boxplots.py --tag noval-sqrtw-lr1e-3 --k 5
    python 4_model_selection/plot_smoothing_boxplots.py --tag noval-sqrtw-lr1e-3 --k 1
    python 4_model_selection/plot_smoothing_boxplots.py --tag d5-noval-sqrtw-lr1e-3 --subset d5 --k 1

Output: figures/model_selection/boxplots_smoothing_<set>_<pool>_<model>_w<window>_<tag>_k<k>w10-w0.{pdf,png}
        (w10-w0: the two DCM smoothing windows compared)
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DEFAULT_W, DETECTOR_SUBSETS, DETECTORS, OUTPUT_DIR, REPO_DIR, avusi_name, ndcg_name  # noqa: E402
from plot_selection_boxplots import (K_LABELS, KW_LABELS, MEASURE_NAMES, PALETTE, PARAMS_NOTE, SELECTOR_COLORS, SELECTOR_NAMES,  # noqa: E402
                                     data_desc)

COMB_DIR = os.path.join(OUTPUT_DIR, 'combination')
SMOOTHED = {k: [ndcg_name(k), avusi_name(k)] for k in (5, 1)}  # the measures at the default smoothing w = 10
# the same measure without smoothing (common.NOSMOOTH_MEASURES)
W0 = {m: ndcg_name(k, 0) if m.startswith('NDCG') else avusi_name(k, 0) for k, ms in SMOOTHED.items() for m in ms}


def load(path, name, measures):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    missing = [W0[m] for m in measures if W0[m] not in df.columns]
    if missing:
        print(f'{os.path.basename(path)}: no {missing} (run evaluate_combination.py --no-smoothing), skipped')
        return None
    return df.assign(algorithm=name)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--set', default='test')
    p.add_argument('--model', default='convnet')
    p.add_argument('--window-size', type=int, default=32)
    p.add_argument('--tag', default='noval-sqrtw-lr1e-3')
    p.add_argument('--subset', choices=sorted(DETECTOR_SUBSETS))
    p.add_argument('--k', type=int, choices=sorted(SMOOTHED), default=5, help='cutoff k of NDCG@k / aVUSi@k')
    p.add_argument('--n-mix', type=int, default=3, help='N of the avg-topN mixes')
    p.add_argument('--no-title', action='store_true')
    args = p.parse_args(argv)

    prefix = f'{args.model}_w{args.window_size}_{args.tag}'
    measures = SMOOTHED[args.k]
    detectors = DETECTOR_SUBSETS[args.subset] if args.subset else DETECTORS
    pool = args.subset or f'd{len(DETECTORS)}'
    d = os.path.join(COMB_DIR, args.set)
    frames = [load(os.path.join(d, f'avgens_{pool}__average_k{len(detectors)}.csv'),
                   'AvgEns' if not args.subset else f'AvgEns-{len(detectors)}', measures)]
    labels = []
    # each selector trained on a w = 10 label, followed by the one trained on the same label at w = 0 (if trained)
    w0_of = {m: m0 for m, m0 in zip(K_LABELS[args.k], KW_LABELS[(args.k, 0)]) if m0 != m}
    for m in [x for m in K_LABELS[args.k] for x in (m, w0_of.get(m)) if x]:
        f = load(os.path.join(d, f'{prefix}_{m}__average_k{args.n_mix}.csv'),
                 f'{SELECTOR_NAMES[m]} avg-top{args.n_mix}', measures)
        if f is not None:
            frames.append(f.assign(label=m))
            labels.append(m)
    frames = [f for f in frames if f is not None]
    if not frames:
        p.error('nothing to draw')
    table = pd.concat(frames, ignore_index=True)
    names = list(dict.fromkeys(table.algorithm))

    fig, axes = plt.subplots(1, len(measures), figsize=(6.2 * len(measures), 0.75 * len(names) + 1.6), sharey=True,
                             squeeze=False)
    rows = []
    for ax, m in zip(axes[0], measures):
        for i, name in enumerate(names):
            g = table[table.algorithm == name]
            lab = g.label.iloc[0] if 'label' in g and isinstance(g.label.iloc[0], str) else None
            color = SELECTOR_COLORS[lab] if lab else PALETTE.get('AvgEns', '#ff7f0e')
            y = len(names) - 1 - i
            for off, col, hatch, alpha in [(0.18, m, None, 0.9), (-0.18, W0[m], '///', 0.35)]:
                bp = ax.boxplot(g[col].dropna(), positions=[y + off], vert=False, widths=0.3, patch_artist=True,
                                showmeans=True, flierprops=dict(markersize=2, alpha=0.4),
                                meanprops=dict(marker='D', markerfacecolor='white', markeredgecolor='black',
                                               markersize=4), medianprops=dict(color='black'))
                bp['boxes'][0].set(facecolor=color, alpha=alpha, hatch=hatch, edgecolor='black')
            diff = g[W0[m]] - g[m]
            pval = wilcoxon(g[W0[m]], g[m]).pvalue if (diff != 0).any() else 1.0
            rows.append({'algorithm': name, 'measure': MEASURE_NAMES[m], 'w10': g[m].mean(), 'w0': g[W0[m]].mean(),
                         'w0 - w10': diff.mean(), 'p (Wilcoxon)': pval, 'n': len(g)})
            ax.annotate(f'{diff.mean():+.3f}', (1.0, y), xycoords=('axes fraction', 'data'), xytext=(4, 0),
                        textcoords='offset points', va='center', fontsize=8,
                        color='black' if pval < 0.05 else '#888888')
        ax.set_title(f'{MEASURE_NAMES[m]} vs {MEASURE_NAMES[W0[m]]}', fontsize=11)
        ax.set_xlabel('value per series')
        ax.grid(axis='x', alpha=0.3)
    axes[0][0].set_yticks(range(len(names)), names[::-1])
    axes[0][-1].legend(handles=[Patch(facecolor='#999999', edgecolor='black', label='w = 10 (default smoothing)'),
                                Patch(facecolor='#999999', alpha=0.35, hatch='///', edgecolor='black',
                                      label='w = 0 (no smoothing)')],
                       loc='lower left', fontsize=8, framealpha=0.9)
    res = pd.DataFrame(rows)
    print(res.round(4).to_string(index=False))
    n = table.series.nunique()
    if not args.no_title:
        fig.suptitle(f'Synthetic, {args.set} set ({n} series), {len(detectors)} detectors: NDCG@{args.k} and '
                     f'aVUSi@{args.k} with and without DCM smoothing, AvgEns and selectors {prefix} '
                     f'(avg-top{args.n_mix})\n'
                     + (data_desc(prefix, labels) + '\n' if labels else '')
                     + f'Right of each row: mean of (w = 0) - (w = 10) per series, black if Wilcoxon p < 0.05; '
                       f'diamond: mean. k = cutoff of NDCG@k / aVUSi@k; avg-top{args.n_mix}: mix of the '
                       f'{args.n_mix} detectors with the highest mean probability\nMS-<label>: selector trained on that label, '
                       f'{PARAMS_NOTE}',
                     fontsize=9.5, y=1.0, va='bottom')
    fig.tight_layout()
    stem = os.path.join(REPO_DIR, 'figures', 'model_selection',
                        f'boxplots_smoothing_{args.set}_{pool}_{prefix}_k{args.k}w{DEFAULT_W}-w0')
    for ext in ('pdf', 'png'):
        fig.savefig(f'{stem}.{ext}', dpi=300, bbox_inches='tight')
    print(f'Saved {os.path.relpath(stem, REPO_DIR)}.pdf and .png')


if __name__ == '__main__':
    main()
