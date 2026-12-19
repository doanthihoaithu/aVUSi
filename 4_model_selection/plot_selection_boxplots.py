"""
Boxplots of VUS-PR, NDCG@5 and aVUSi@5 (names with their parameters, common.py) per series, for the three selectors optimised for those measures (one trained on
each label metric) next to the 10 detectors, AvgEns and the Oracle of each measure. Style follows Fig. 1 of the
paper (reproduce_results/plot_figures_for_the_paper.py): grey detectors, orange AvgEns, white Oracle, boxes sorted
by median, white dots = means.

    python 4_model_selection/plot_selection_boxplots.py                       # test set, ConvNet w=32, vote
    python 4_model_selection/plot_selection_boxplots.py --set val --decision mean_prob
    python 4_model_selection/plot_selection_boxplots.py --families ConvNet=convnet_w32_sqrtw-lr1e-3 \
        ROCKET=rocket_w32_sqrtw-wd1e-2-k1000                    # several selector families in one figure (hatched 2nd)
    python 4_model_selection/plot_selection_boxplots.py --manuscript    # ConvNet, avg-topN only, VUS-PR and NDCG panels,
                                                                        # no static mix, no title
    python 4_model_selection/plot_selection_boxplots.py --manuscript --horizontal   # panels stacked, names on x
    python 4_model_selection/plot_selection_boxplots.py --tag d5-sqrtw-lr1e-3 --subset d5 --no-static --horizontal
                                     # 5-class selectors: only their 5 detectors, AvgEns and Oracle over those 5
    python 4_model_selection/plot_selection_boxplots.py --panels VUS_PR-L64 NDCG-k5-w10   # no aVUSi panel; adds
                                                     # _VUS_PR-L64-NDCG-k5-w10 to the file name
    python 4_model_selection/plot_selection_boxplots.py --tag d5-sqrtw-lr1e-3 --subset d5 --no-static --horizontal \
        --weightings average --test-subset d5_ratio3_seed0   # all panels on the union of the balanced test subsets
                                                             # (--test-subset-label AVUSI-k5-w10-M50-L64: only the aVUSi-balanced one)
    python 4_model_selection/plot_selection_boxplots.py --tag noval-sqrtw-lr1e-3 --k 1   # one figure per k: panels
        # VUS-PR, NDCG@1, aVUSi@1 and the selectors trained on those labels and on AddC@1, HarC@1 (--k 5: k = 5)
    python 4_model_selection/plot_selection_boxplots.py --tag noval-sqrtw-lr1e-3 --k 5 --base-panels --horizontal
        # the same selectors, only the VUS-PR and NDCG@k panels; adds _base to the file name
    python 4_model_selection/plot_selection_boxplots.py --tag d7-noval-sqrtw-lr1e-3 --subset d7 --weightings average \
        --no-static --horizontal --k 1 --w 0 --base-panels --for-manuscript
        # figure of Sect. 6 of the manuscript: no title, saved in figures/model_selection/manuscript/ and copied to
        # <manuscript project>/figures/model_selection/ (AVUSI_MANUSCRIPT_DIR, default aVUSi_overleaf; "" to skip)

Inputs: results/settings_six/model_selection/{metrics,split}.csv and predictions/<model>_w<w>[_<tag>]_<label>.csv
Output: figures/model_selection/[manuscript/]boxplots_<set>_<pool>_<prefix or families>_<decision>[_with_ensembles]_k<k>w<w>[_base]
        [_<panels>][_bal-<subset>][_horizontal].{pdf,png}; k, w: of the labels and panels (k5w10 without --k)
        with <pool> the detector pool of the figure: d10 (all detectors) or the --subset name (d5); --name overrides it.
"""
import argparse
import os
import re
import shutil
import sys
import textwrap

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams['mathtext.default'] = 'regular'  # subscripts of the selector names take the label's font (bold, colour)
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DERIVED_LABELS, DETECTOR_SUBSETS, DETECTORS, LABEL_METRICS, MEASURES_ALL,  # noqa: E402
                    NOSMOOTH_MEASURES, OUTPUT_DIR, REPO_DIR, SELECTOR_LABELS, SET_MEMBERS, VUS_PR, avusi_name,
                    display_name, ndcg_name, parse_name, short_name, VUS_L, DEFAULT_K, DEFAULT_W, DEFAULT_M)
from evaluate_selection import evaluate  # noqa: E402
from metrics.plot_style import DETECTOR_LABELS  # noqa: E402

MEASURES = [*MEASURES_ALL, *NOSMOOTH_MEASURES]  # every measure in the tables; NaN where not computed (k = 1, w = 0)
BASE_PANELS = list(LABEL_METRICS)  # default panels (the paper's measures at k = 5)
# display names carry the measure's parameters (common.display_name): 'aVUSi@5 (w=10, M=50, L=64)'
MEASURE_NAMES = {m: display_name(m) for m in [*MEASURES_ALL, *NOSMOOTH_MEASURES]}
DETECTOR_NAMES = {d: DETECTOR_LABELS[d] for d in DETECTORS}  # display names of the shared style (metrics/plot_style.py)
LABEL_NAMES = {m: display_name(m) for m in SELECTOR_LABELS}
# selector trained on label m: 'MS-aVUSi@5' with the label's DCM smoothing window w as a subscript (mathtext, short in
# tick labels and legends): 'MS-aVUSi@5' + '$_{10}$', w = 0: '$_{0}$'; VUS-PR (no w): 'MS-VUS-PR'. M and L, the same
# for every label, only in PARAMS_NOTE
def param_subscript(m):
    w = parse_name(m)[1].get('w')
    return '' if w is None else f'$_{{{w}}}$'


SELECTOR_NAMES = {m: f'MS-{short_name(m)}' + param_subscript(m) for m in SELECTOR_LABELS}
PARAMS_NOTE = (f'subscript of MS-<label>: DCM smoothing window w of the label (0: none); parameters: VUS-PR L={VUS_L}; NDCG@k w={DEFAULT_W}; aVUSi@k w={DEFAULT_W}, M={DEFAULT_M}, L={VUS_L}; '
               f'AddC@k, HarC@k: arithmetic, harmonic mean of VUS-PR and NDCG@k')
# as _METRIC_STYLE in the paper script; AddC / HarC (not in the paper's palette): tab10 brown, olive. Colours follow
# the role (VUS-PR, NDCG, aVUSi, AddC, HarC), not the parameters: one figure per k, see --k
ROLE_COLORS = {'VUS_PR': '#9467bd', 'NDCG': '#1f77b4', 'AVUSI': '#d62728', 'ADDC': '#8c564b', 'HARC': '#bcbd22'}
ROLE_ENSEMBLE_COLORS = {  # top-k mixing: light tint for `average` weights, medium tint for `vote` weights
    'average': {'VUS_PR': '#cdb5e8', 'NDCG': '#9ecae9', 'AVUSI': '#f4a3a3', 'ADDC': '#c49c94', 'HARC': '#dbdb8d'},
    'vote': {'VUS_PR': '#ad88d4', 'NDCG': '#5fa2d6', 'AVUSI': '#e8676a', 'ADDC': '#a87b6f', 'HARC': '#cdcd55'},
}
SELECTOR_COLORS = {m: ROLE_COLORS[parse_name(m)[0]] for m in SELECTOR_LABELS}
ENSEMBLE_COLORS = {wt: {m: c[parse_name(m)[0]] for m in SELECTOR_LABELS} for wt, c in ROLE_ENSEMBLE_COLORS.items()}
WEIGHTING_NAMES = {'average': 'avg', 'vote': 'vote'}
STATIC_COLOR = '#2ca02c'
PALETTE = {**{n: '#CCCCCC' for n in DETECTOR_NAMES.values()}, 'AvgEns': '#FF7133', 'Oracle': 'white',
           **{SELECTOR_NAMES[m]: SELECTOR_COLORS[m] for m in SELECTOR_LABELS}}
MEAN_PROPS = {'marker': 'o', 'markerfacecolor': 'white', 'markeredgecolor': 'black', 'markersize': '4'}
HATCHES = ['', '///', '...', 'xx']  # per selector family, in the order given
HATCH_OF = {}  # display name -> hatch
TITLE_FONTSIZE = 11
# --k: panels and selector labels of one cutoff (AddC@k / HarC@k are built from VUS-PR and NDCG@k)
# --w 0: the same without DCM smoothing (measures and selector labels at w = 0)
K_PANELS = {k: [VUS_PR, ndcg_name(k), avusi_name(k)] for k in (5, 1)}
K_LABELS = {k: [VUS_PR, ndcg_name(k), avusi_name(k),
                *[m for m in DERIVED_LABELS if parse_name(m)[1]['k'] == k and parse_name(m)[1]['w'] == DEFAULT_W]]
            for k in (5, 1)}
KW_PANELS = {(k, w): [VUS_PR, ndcg_name(k, w), avusi_name(k, w)] for k in (5, 1) for w in (DEFAULT_W, 0)}
KW_LABELS = {(k, w): [*KW_PANELS[(k, w)], *[m for m in DERIVED_LABELS if parse_name(m)[1]['k'] == k
                                            and parse_name(m)[1]['w'] == w]]
             for k in (5, 1) for w in (DEFAULT_W, 0)}


def measure_of(name):
    """Label metric of a selector row ('[<family> ]MS-<measure>[ avg-topN|vote-topN]'), or None (the longest
    selector name that is a whole part of the row name)."""
    found = [m for m in SELECTOR_LABELS if re.search(r'(^| )' + re.escape(SELECTOR_NAMES[m]) + r'( |$)', name)]
    return max(found, key=lambda m: len(SELECTOR_NAMES[m]), default=None)


def combination_rows(eval_set, selector_prefix, family='', static=True, weightings=('average', 'vote'),
                     labels=SELECTOR_LABELS):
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

    for m in labels:
        for wt in weightings:
            g = val[(val.selector == f'{selector_prefix}_{m}') & (val.weighting == wt)]
            if g.empty:  # selector trained without a val set: only a single fixed configuration is shown
                g = summary[(summary.set == eval_set) & (summary.selector == f'{selector_prefix}_{m}')
                            & (summary.weighting == wt)]
                if len(g) != 1:
                    continue
            # ties -> larger k (with vote weights k = 2 and k = 3 are often identical)
            best = g.sort_values([m, 'k'], ascending=[False, False]).iloc[0]
            # top-N mixing: N detectors mixed (column k of evaluate_combination.py), not the k of NDCG@k / aVUSi@k
            name = f'{family}{SELECTOR_NAMES[m]} {WEIGHTING_NAMES[wt]}-top{best.k}'
            PALETTE[name] = ENSEMBLE_COLORS[wt][m]
            out.append((name, load(best)))
    g = val[val.selector.str.startswith('static_')]
    if static and not g.empty:
        best = g.sort_values(['AVUSI-k5-w10-M50-L64', 'k'], ascending=[False, True]).iloc[0]
        df = load(best)
        used = [DETECTOR_NAMES[c[2:]] for c in df.columns if c.startswith('w_') and df[c].iloc[0] > 0]
        name = 'Static ' + '+'.join(used)
        PALETTE[name] = STATIC_COLOR
        out.append((name, df))
    return out


def avg_ens_rows(eval_set, metrics, subset):
    """Per-series AvgEns of a configuration: the paper AvgEns over the 10 detectors (metrics.csv) or, for a named
    detector subset, the AvgEns over it (evaluate_combination.py avgens_<subset>)."""
    if subset is None:
        return metrics[metrics.algorithm == 'avg_ens'].reindex(columns=['series', *MEASURES])
    n = len(DETECTOR_SUBSETS[subset])
    path = os.path.join(OUTPUT_DIR, 'combination', eval_set, f'avgens_{subset}__average_k{n}.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path}: run evaluate_combination.py --set {eval_set} --selectors avgens_{subset} '
                                f'--weightings average --k {n} first')
    return pd.read_csv(path).reindex(columns=['series', *MEASURES])


def long_table(eval_set, families, decision, with_combination=True, weightings=('average', 'vote'), static=True,
               subset=None, labels=SELECTOR_LABELS):
    """series, algorithm (display name), one column per measure on one set; Oracle is per measure (max over detectors).
    families: [(display prefix, selector prefix)]; the display prefix is '' when there is one family.
    subset: name in common.DETECTOR_SUBSETS for selectors trained on that subset only: the base detectors, AvgEns and
    Oracle are then those of the subset (the other detectors are left out of the figure)."""
    detectors = DETECTOR_SUBSETS[subset] if subset else DETECTORS
    metrics = pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics.csv'))
    split = pd.read_csv(os.path.join(OUTPUT_DIR, 'split.csv'))
    metrics = metrics[metrics.set.isin(SET_MEMBERS[eval_set])]
    metrics = metrics.reindex(columns=[*metrics.columns, *[m for m in MEASURES if m not in metrics.columns]])
    base = metrics[metrics.algorithm.isin(detectors)].copy()
    base['algorithm'] = base.algorithm.map(DETECTOR_NAMES)
    oracle = metrics[metrics.algorithm.isin(detectors)].groupby('series', as_index=False)[MEASURES].max()
    frames = [base[['series', 'algorithm', *MEASURES]], avg_ens_rows(eval_set, metrics, subset).assign(algorithm='AvgEns'),
              oracle.assign(algorithm='Oracle')]
    for i, (family, selector_prefix) in enumerate(families):
        for m in labels:
            name = f'{selector_prefix}_{m}'
            path = os.path.join(OUTPUT_DIR, 'predictions', name + '.csv')
            if not os.path.exists(path) and m not in LABEL_METRICS:
                continue  # the other labels (k = 1, AddC, HarC) are optional: drawn only when that selector exists
            if not os.path.exists(path):
                raise FileNotFoundError(f'{path}: train it with train_deep.py / train_rocket.py first')
            preds = pd.read_csv(path)
            chosen = evaluate(name, preds[preds.set.isin(SET_MEMBERS[eval_set])], metrics, split)
            chosen = chosen[chosen.decision == decision]
            display = family + SELECTOR_NAMES[m]
            PALETTE[display] = SELECTOR_COLORS[m]
            HATCH_OF[display] = HATCHES[i]
            frames.append(chosen[['series', *MEASURES]].assign(algorithm=display))
        if with_combination:
            for name, df in combination_rows(eval_set, selector_prefix, family, static=static and i == 0,
                                             weightings=weightings, labels=labels):
                HATCH_OF.setdefault(name, HATCHES[i] if measure_of(name) else '')
                frames.append(df.reindex(columns=['series', *MEASURES]).assign(algorithm=name))
    out = pd.concat(frames, ignore_index=True)
    n = out.groupby('algorithm').series.nunique()
    assert n.nunique() == 1, f'algorithms cover different series: {n.to_dict()}'
    return out


def data_desc(selector_prefix, labels):
    """Train / test description of a selector family, from its predictions (set per series) and training log."""
    counts, epochs = [], None
    for m in labels:
        path = os.path.join(OUTPUT_DIR, 'predictions', f'{selector_prefix}_{m}.csv')
        if not os.path.exists(path):
            continue
        n = pd.read_csv(path, usecols=['series', 'set']).groupby('set').series.nunique()
        counts.append({k: int(n.get(k, 0)) for k in ('train', 'val', 'test', 'dropped')})
        log = os.path.join(OUTPUT_DIR, 'training', f'{selector_prefix}_{m}.csv')
        if epochs is None and os.path.exists(log):
            epochs = len(pd.read_csv(log))
    if not counts:
        return ''
    c = pd.DataFrame(counts)
    val, test = int(c.val.iloc[0]), int(c.test.iloc[0])
    lo, hi = int(c.train.min()), int(c.train.max())
    pool = int((c.train + c.dropped).iloc[0])  # series the train subset was taken from
    # paper series: the batches of the paper's results (train + val of build_labels.py); the others are the test set
    if not c.dropped.any():
        out = f'Train: the {lo} train series' if val else f'Train: all {lo} paper series (train + val pooled)'
    elif lo == hi:
        out = f'Train: {lo} of the {pool} {"train" if val else "paper"} series (one subset for all selectors)'
    else:
        out = f'Train: {lo}-{hi} of the {pool} {"train" if val else "paper"} series (subset per selector)'
    out += (f', model of the best epoch on the {val} val series' if val else
            ', no val set, model of the last epoch' + (f' ({epochs})' if epochs else ''))
    return out + f'. Test: the {test} non-paper series, never used in training.'


MANUSCRIPT_DIR = os.environ.get('AVUSI_MANUSCRIPT_DIR', os.path.join(REPO_DIR, 'aVUSi_overleaf'))
MANUSCRIPT_FIG_DIR = 'figures/model_selection'  # where the manuscript includes the model selection figures from


def copy_to_manuscript(save_stem):
    """Copy the saved pdf into the manuscript project (skipped if it does not exist); returns the destination."""
    if not MANUSCRIPT_DIR or not os.path.isdir(MANUSCRIPT_DIR):
        return None
    dest = os.path.join(MANUSCRIPT_DIR, MANUSCRIPT_FIG_DIR, os.path.basename(save_stem) + '.pdf')
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.copyfile(save_stem + '.pdf', dest)
    return dest


def plot(table, title, save_stem, panels=BASE_PANELS, horizontal=False):
    """One panel per measure, boxes sorted by median. Default: panels side by side, boxes horizontal (names on the
    y axis). horizontal=True: panels stacked, boxes vertical with names along the x axis (as Fig. 2 of the paper)."""
    n_rows = table.algorithm.nunique()
    if horizontal:  # room below each panel for its rotated names (60 deg), the longest without its mathtext markup
        longest = max(len(re.sub(r'\$_\{(.*?)\}\$', lambda g: g[1].replace(r'\,', ''), a)) for a in table.algorithm.unique())
        size = [0.42 * n_rows + 1.5, (2.6 + 0.11 * longest) * len(panels)]
    else:
        size = [6.3 * len(panels), 0.48 * n_rows + 1]
    if title:  # wrap to the figure width, so a long title does not widen the saved (tight) figure
        title = '\n'.join(textwrap.fill(line, int(size[0] * 8.5 * 15 / TITLE_FONTSIZE)) for line in title.split('\n'))
    fig, axes = plt.subplots(*((len(panels), 1) if horizontal else (1, len(panels))), figsize=size, squeeze=False)
    axes = axes[:, 0] if horizontal else axes[0]
    for ax, m in zip(axes, panels):
        order = table.groupby('algorithm')[m].median().sort_values(ascending=False).index
        xy = dict(x='algorithm', y=m) if horizontal else dict(x=m, y='algorithm')
        sns.boxplot(data=table, **xy, hue='algorithm', order=order, palette=PALETTE, dodge=False,
                    showfliers=False, showmeans=True, meanprops=MEAN_PROPS, ax=ax, legend=False)
        for patch in ax.patches:  # hatch by row: the box's centre along the category axis is its position in `order`
            row = int(round(patch.get_path().vertices[:, 0 if horizontal else 1].mean()))
            if 0 <= row < len(order) and HATCH_OF.get(order[row]):
                patch.set_hatch(HATCH_OF[order[row]])
                patch.set_edgecolor('#333333')
        labels = ax.get_xticklabels() if horizontal else ax.get_yticklabels()
        for label in labels:
            text = label.get_text()
            label.set_fontsize(13 if horizontal else 14)
            if measure_of(text) or text.startswith('Static ') or text in ('AvgEns', 'Oracle'):
                label.set_weight('bold')
            if measure_of(text):  # selectors and their top-k mixing: the selector's colour
                label.set_color(SELECTOR_COLORS[measure_of(text)])
            elif text == 'AvgEns' or text.startswith('Static '):
                label.set_color(PALETTE[text])
        if horizontal:
            plt.setp(labels, rotation=60, ha='right', rotation_mode='anchor')
            ax.set_ylabel(MEASURE_NAMES[m].replace(' (', '\n(', 1), fontsize=16)  # parameters on a 2nd line: fits the panel
            ax.set_xlabel('')
            ax.set_ylim(0, 1)
            ax.grid(axis='y', alpha=0.3)
        else:
            ax.set_xlabel(MEASURE_NAMES[m], fontsize=16)
            ax.set_ylabel('')
            ax.set_xlim(0, 1)
            ax.grid(axis='x', alpha=0.3)
    if horizontal:
        axes[-1].set_xlabel('Detector / ensemble / selector', fontsize=14)
    else:
        axes[0].set_ylabel('Detector / ensemble / selector', fontsize=14)
    fig.tight_layout()
    if title:  # above the axes (the tight bounding box of the saved figure grows to include it), so it never overlaps
        fig.suptitle(title, fontsize=TITLE_FONTSIZE, y=1.0, va='bottom')
    os.makedirs(os.path.dirname(save_stem), exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{save_stem}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--set', choices=sorted(SET_MEMBERS), default='test',
                   help='paper = train + val: the training series of selectors trained without val')
    p.add_argument('--model', default='convnet')
    p.add_argument('--window-size', type=int, default=32)
    p.add_argument('--tag', default='sqrtw-lr1e-3', help="'' for the untagged run")
    p.add_argument('--decision', choices=['vote', 'mean_prob'], default='vote')
    p.add_argument('--no-combination', action='store_true', help='leave out the top-k mixing and static rows')
    p.add_argument('--weightings', nargs='+', choices=['average', 'vote'], default=['average', 'vote'],
                   help='top-k weighting mechanisms to show (each with its best k on val)')
    p.add_argument('--families', nargs='+', metavar='NAME=PREFIX',
                   help='several selector families, e.g. ConvNet=convnet_w32_sqrtw-lr1e-3 (overrides --model/--tag)')
    p.add_argument('--panels', nargs='+', choices=MEASURES, default=BASE_PANELS,
                   help='measures to draw, one panel each (names of common.py, e.g. NDCG-k1-w10)')
    p.add_argument('--k', type=int, choices=sorted(K_PANELS),
                   help='one figure per NDCG/aVUSi cutoff: panels VUS-PR, NDCG@k, aVUSi@k and only the selectors '
                        'trained on those labels and on AddC@k, HarC@k; the file name has _k<k>w<w> (k5w10 without --k)')
    p.add_argument('--w', type=int, choices=[DEFAULT_W, 0],
                   help='with --k: DCM smoothing window of the NDCG / aVUSi panels and labels (default 10); --w 0: the '
                        'measures without smoothing and the selectors trained on them; _k<k>w0 in the file name')
    p.add_argument('--label-w', type=int, choices=[DEFAULT_W, 0],
                   help='with --k: DCM smoothing window of the selectors\' labels when it differs from --w, e.g. '
                        '--w 10 --label-w 0: selectors trained on the w = 0 labels, panels at w = 10; adds '
                        '_labels-w<w> to the file name')
    p.add_argument('--base-panels', action='store_true',
                   help='with --k: only the panels of the two base measures, VUS-PR and NDCG@k (no aVUSi@k panel); '
                        'adds _base to the file name')
    p.add_argument('--no-static', action='store_true', help='leave out the static top-k mix')
    p.add_argument('--subset', choices=sorted(DETECTOR_SUBSETS),
                   help='selectors trained on this detector subset (e.g. d5): show only its detectors, with AvgEns '
                        'and Oracle over them')
    p.add_argument('--test-subset', metavar='NAME',
                   help='class-balanced test subsets (extract_test_subset.py, e.g. d5_ratio3_seed0): every panel uses '
                        'the union of the subsets balanced on each label metric; adds _bal-<NAME> to the file name')
    p.add_argument('--test-subset-label', choices=MEASURES,
                   help='with --test-subset: only the subset balanced on this label metric instead of the union; '
                        'adds -<LABEL> to the file name')
    p.add_argument('--no-title', action='store_true')
    p.add_argument('--for-manuscript', action='store_true',
                   help='no title, no w subscript in the selector names; save in figures/model_selection/manuscript/ and copy the pdf to the manuscript '
                        f'project ({MANUSCRIPT_FIG_DIR}/ of AVUSI_MANUSCRIPT_DIR, default aVUSi_overleaf)')
    p.add_argument('--horizontal', action='store_true',
                   help='panels stacked, vertical boxes with names along the x axis; adds _horizontal to the file name')
    p.add_argument('--name', help='output file stem under figures/model_selection/ (default: built from the options)')
    p.add_argument('--manuscript', action='store_true',
                   help='= --weightings average --panels VUS_PR-L64 NDCG-k5-w10 --no-static --no-title '
                        '--name boxplots_test_convnet_selection_manuscript (ConvNet defaults)')
    args = p.parse_args(argv)
    if args.manuscript:
        args.weightings, args.panels, args.no_static, args.no_title = ['average'], ['VUS_PR-L64', 'NDCG-k5-w10'], True, True
        args.name = args.name or f'boxplots_{args.set}_{args.model}_selection_manuscript'
    if args.for_manuscript:  # no title; no w subscript in the selector names (it reads as part of k, e.g. @1_0)
        args.no_title = True
        SELECTOR_NAMES.update({m: re.sub(r'\$_\{[^}]*\}\$', '', name) for m, name in SELECTOR_NAMES.items()})

    labels = K_LABELS[5]  # without --k: the selectors at k = 5 (k = 1 ones only with --k 1, never in the same figure)
    if args.w is not None and not args.k:
        p.error('--w needs --k')
    if args.k:
        w = DEFAULT_W if args.w is None else args.w
        args.panels, labels = KW_PANELS[(args.k, w)], KW_LABELS[(args.k, w if args.label_w is None else args.label_w)]
        if args.base_panels:
            args.panels = [m for m in args.panels if parse_name(m)[0] in ('VUS_PR', 'NDCG')]
    elif args.base_panels or args.label_w is not None:
        p.error('--base-panels and --label-w need --k')
    if args.families:
        families = [tuple(f.split('=', 1)) for f in args.families]
        families = [(name + ' ', prefix) for name, prefix in families]
        prefix = '_vs_'.join(name.strip() for name, _ in families)
        selectors = ', '.join(f'{n.strip()} = {p}' + (' (hatched)' if i else '') for i, (n, p) in enumerate(families))
    else:
        prefix = f'{args.model}_w{args.window_size}{"_" + args.tag if args.tag else ""}'
        families, selectors = [('', prefix)], prefix
    table = long_table(args.set, families, args.decision, with_combination=not args.no_combination,
                       weightings=args.weightings, static=not args.no_static, subset=args.subset,
                       labels=labels)
    if args.test_subset:  # one set of series for every panel: the union of the per-label-metric balanced subsets
        if args.set != 'test':
            p.error('--test-subset needs --set test')
        subsets = pd.read_csv(os.path.join(OUTPUT_DIR, 'test_subsets', args.test_subset + '.csv'))
        if args.test_subset_label:
            subsets = subsets[subsets.label_metric == args.test_subset_label]
        table = table[table.series.isin(subsets.series)]
    elif args.test_subset_label:
        p.error('--test-subset-label needs --test-subset')
    n = table.series.nunique()
    pool_tag = args.subset or f'd{len(DETECTORS)}'  # detector pool in the file name: d10, d5, ...
    pool = (f'{len(DETECTOR_SUBSETS[args.subset])} detectors '
            f'({", ".join(DETECTOR_NAMES[d] for d in DETECTOR_SUBSETS[args.subset])})' if args.subset
            else f'{len(DETECTORS)} detectors')
    mixing = {'average': 'avg-topN: mix of the N detectors with the highest mean probability',
              'vote': 'vote-topN: mix of the N detectors with the highest vote share'}
    mixing = '' if args.no_combination else ''.join(f'; MS-<measure> {mixing[w]}' for w in args.weightings)
    series_desc = f'{n} series'
    if args.test_subset:
        series_desc += (f': subset balanced on the {MEASURE_NAMES[args.test_subset_label]} label ({args.test_subset})'
                        if args.test_subset_label else
                        f': union of the subsets balanced on each label ({args.test_subset})')
    set_desc = {'paper': 'train set (the selectors\' training series, in-sample)', 'test': 'test set'}.get(
        args.set, f'{args.set} set')
    data = data_desc(families[0][1], labels)
    note = PARAMS_NOTE if args.w is None else PARAMS_NOTE.replace(f'w={DEFAULT_W};', f'w={args.w};').replace(
        f'w={DEFAULT_W}, M', f'w={args.w}, M')  # the w of the measures in the panels
    ks = f'; @k: cutoff k of NDCG@k and aVUSi@k, unrelated to N;\n{note}'
    title = (f'Synthetic, {set_desc} ({series_desc}), {pool}: selectors {selectors} trained on each measure\n'
             + (f'{data}\n' if data else '') +
             f'(AvgEns and Oracle over the same detectors; MS-<measure>: one detector, {args.decision}{mixing}{ks})')
    suffix = '' if args.no_combination else '_with_ensembles'
    stem = os.path.join(REPO_DIR, 'figures', 'model_selection', *(['manuscript'] if args.for_manuscript else []),
                        args.name or f'boxplots_{args.set}_{pool_tag}_{prefix}_{args.decision}{suffix}')
    if not args.name:  # k and w of the labels / panels, always written (without --k: k = 5, w = 10)
        stem += f'_k{args.k or DEFAULT_K}w{DEFAULT_W if args.w is None else args.w}'
    if not args.name and args.k:
        stem += '_base' if args.base_panels else ''
        stem += f'_labels-w{args.label_w}' if args.label_w is not None and args.label_w != (args.w or DEFAULT_W) else ''
    elif not args.name and set(args.panels) != set(BASE_PANELS):  # other panels: do not overwrite the full figure
        stem += '_' + '-'.join(m for m in MEASURES if m in args.panels)
    if not args.name and args.test_subset:
        stem += f'_bal-{args.test_subset}' + (f'-{args.test_subset_label}' if args.test_subset_label else '')
    if args.horizontal:
        stem += '_horizontal'
    plot(table, None if args.no_title else title, stem, panels=args.panels, horizontal=args.horizontal)
    means = table.groupby('algorithm')[args.panels].mean().sort_values(args.panels[-1], ascending=False)
    print(means.rename(columns=MEASURE_NAMES).round(3).to_string())
    print(f'Saved {os.path.relpath(stem, REPO_DIR)}.pdf and .png')
    if args.for_manuscript:
        dest = copy_to_manuscript(stem)
        print(f'Copied to {os.path.relpath(dest, REPO_DIR)}' if dest else f'{MANUSCRIPT_DIR}: not found, not copied')


if __name__ == '__main__':
    main()
