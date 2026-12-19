"""
Summary table of Sect. 6 of the manuscript: the five selectors of one family (labels VUS-PR, NDCG@k, aVUSi@k, AddC@k,
HarC@k at one k, w) on the test set, as a single pick (vote) and as the avg-topN mix, with their mean VUS-PR, NDCG@k
and explained precision at the top q of the timestamps (EP@q, evaluate_explained_precision.py) and its two factors:
the precision of the alarms and the mean NDCG@k over the true positives (NDCG_TP, mean over the series with at least
one true positive). The AddC and HarC selectors are compared with the aVUSi one by the paired two-sided Wilcoxon
signed-rank test over the series (marker when p < --alpha); the best value of each column and selection mode is bold.

    python 4_model_selection/make_selection_table.py          # d7, k = 1, w = 0, q = 1%, avg-top3

Inputs: results/settings_six/model_selection/{metrics,selection_per_series}.csv, combination/<set>/<selector>__average_k<N>.csv
        and explained_precision/<set>_<pool>_<prefix>_vote_top<N>.csv
Output: figures/model_selection/manuscript/table_selection_<set>_<pool>_k<k>w<w>.tex, copied to the manuscript
        project's tables/ (AVUSI_MANUSCRIPT_DIR, default aVUSi_overleaf; "" to skip)
"""
import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUTPUT_DIR, REPO_DIR, SET_MEMBERS, VUS_PR, VUS_L, DEFAULT_M, avusi_name, ndcg_name  # noqa: E402

MANUSCRIPT_DIR = os.environ.get('AVUSI_MANUSCRIPT_DIR', os.path.join(REPO_DIR, 'aVUSi_overleaf'))


def labels(k, w):
    """(label metric, LaTeX name) of the five selectors, in table order."""
    return [(VUS_PR, r'MS-{\vuspr}'), (ndcg_name(k, w), f'MS-NDCG@{k}'), (avusi_name(k, w), rf'MS-{{\avusi}}@{k}'),
            (f'ADDC-k{k}-w{w}-L{VUS_L}', f'MS-$AddC$@{k}'), (f'HARC-k{k}-w{w}-L{VUS_L}', f'MS-$HarC$@{k}')]


def ep_name(label, n=None):
    """Algorithm name of a selector in the explained precision files (plot_selection_boxplots.SELECTOR_NAMES)."""
    from metrics.names import parse_name, short_name
    w = parse_name(label)[1].get('w')
    name = f'MS-{short_name(label)}' + ('' if w is None else f'$_{{{w}}}$')
    return name + (f' avg-top{n}' if n else '')


def per_series(args, prefix):
    """{(mode, label): frame indexed by series with VUS-PR, NDCG, EP, precision, NDCG_TP}."""
    metrics = pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics.csv'))
    sel = pd.read_csv(os.path.join(OUTPUT_DIR, 'selection_per_series.csv'))
    ep = pd.read_csv(os.path.join(OUTPUT_DIR, 'explained_precision',
                                  f'{args.set}_{args.subset}_{prefix}_vote_top{args.n}.csv'))
    ep = ep[(ep.q == args.q) & (ep.k == args.k) & (ep.w == args.w)].set_index(['algorithm', 'series'])
    ndcg = ndcg_name(args.k, args.w)
    out = {}
    for label, _ in labels(args.k, args.w):
        name = f'{prefix}_{label}'
        one = sel[(sel.selector == name) & (sel.decision == 'vote') & sel.set.isin(SET_MEMBERS[args.set])]
        one = one[['series', 'detector']].merge(metrics, left_on=['series', 'detector'],
                                                right_on=['series', 'algorithm']).set_index('series')
        mix = pd.read_csv(os.path.join(OUTPUT_DIR, 'combination', args.set,
                                       f'{name}__average_k{args.n}.csv')).set_index('series')
        for mode, frame, n in (('single', one, None), (f'avg-top{args.n}', mix, args.n)):
            f = frame[[VUS_PR, ndcg]].join(ep.loc[ep_name(label, n), ['EP', 'precision', 'NDCG_TP']])
            assert len(f) == frame.index.nunique() and f[[VUS_PR, ndcg, 'EP']].notna().all().all(), (name, mode)
            out[(mode, label)] = f
    return out


def to_latex(data, args):
    lab = labels(args.k, args.w)
    cols = [(VUS_PR, r'{\vuspr}'), (ndcg_name(args.k, args.w), f'NDCG@{args.k}'),
            ('EP', f'EP@{args.q:.0%}'.replace('%', r'\%')), ('precision', f'Prec.@{args.q:.0%}'.replace('%', r'\%')),
            ('NDCG_TP', f'NDCG@{args.k}' + r'$_\text{TP}$')]
    avusi = avusi_name(args.k, args.w)
    lines = [r'\begin{table}[!tbp]', r'\centering',
             r'\caption{CAPTION}', r'\label{tab:model_selection}',
             r'\resizebox{\columnwidth}{!}{%', r'\begin{tabular}{ll' + 'c' * len(cols) + '}', r'\toprule',
             'Selection & Selector & ' + ' & '.join(c for _, c in cols) + r' \\', r'\midrule']
    modes = list(dict.fromkeys(m for m, _ in data))
    for i, mode in enumerate(modes):
        means = {(lbl, c): data[(mode, lbl)][c].mean() for lbl, _ in lab for c, _ in cols}  # NaN NDCG_TP skipped
        best = {c: max(means[(lbl, c)] for lbl, _ in lab) for c, _ in cols}
        for j, (lbl, name) in enumerate(lab):
            cells = []
            for c, _ in cols:
                v = means[(lbl, c)]
                cell = f'{v:.3f}'
                if round(v, 3) == round(best[c], 3):
                    cell = rf'\textbf{{{cell}}}'
                if lbl.startswith(('ADDC', 'HARC')):  # paired test against the aVUSi selector
                    a, b = data[(mode, avusi)][c], data[(mode, lbl)][c]
                    d = (a - b).dropna()
                    if (d != 0).any() and wilcoxon(d).pvalue < args.alpha:
                        cell += r'$^\dagger$'
                cells.append(cell)
            first = (rf'\multirow{{{len(lab)}}}{{*}}{{{"Single" if mode == "single" else mode}}}' if j == 0 else '')
            lines.append(f'{first} & {name} & ' + ' & '.join(cells) + r' \\')
        lines.append(r'\midrule' if i < len(modes) - 1 else r'\bottomrule')
    lines += [r'\end{tabular}', '}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--set', default='test', choices=sorted(SET_MEMBERS))
    p.add_argument('--subset', default='d7')
    p.add_argument('--prefix', default='convnet_w32_d7-noval-sqrtw-lr1e-3')
    p.add_argument('--k', type=int, default=1)
    p.add_argument('--w', type=int, default=0)
    p.add_argument('--q', type=float, default=0.01)
    p.add_argument('--n', type=int, default=3, help='N of the avg-topN mix')
    p.add_argument('--alpha', type=float, default=0.01, help='level of the Wilcoxon marker')
    args = p.parse_args(argv)
    data = per_series(args, args.prefix)
    tex = to_latex(data, args).replace(r'\caption{CAPTION}', r'\caption{' + (
        rf'Model selection over the {args.subset[1:]} detectors on the {data[("single", VUS_PR)].shape[0]} synthetic '
        rf'test series: mean {{\vuspr}} ($\mathcal{{L}}={VUS_L}$), NDCG@{args.k} ($w={args.w}$), explained precision '
        rf'at the top {args.q:.0%} of the timestamps (EP@{args.q:.0%}) and its two factors, the precision of these '
        rf'alarms (Prec.@{args.q:.0%}) and the mean NDCG@{args.k} of the correct alarms (NDCG@{args.k}$_\text{{TP}}$). '
        rf'Labels use $k={args.k}$, $w={args.w}$, $M={DEFAULT_M}$. Bold: best value per column and selection mode. '
        rf'$\dagger$: differs from MS-{{\avusi}}@{args.k} (paired Wilcoxon signed-rank test, $p<{args.alpha}$).'
    ).replace('%', r'\%') + '}')
    out = os.path.join(REPO_DIR, 'figures', 'model_selection', 'manuscript',
                       f'table_selection_{args.set}_{args.subset}_k{args.k}w{args.w}.tex')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        f.write(tex)
    print(tex)
    print(f'Saved {os.path.relpath(out, REPO_DIR)}')
    if MANUSCRIPT_DIR and os.path.isdir(MANUSCRIPT_DIR):
        dest = os.path.join(MANUSCRIPT_DIR, 'tables', os.path.basename(out))
        shutil.copyfile(out, dest)
        print(f'Copied to {os.path.relpath(dest, REPO_DIR)}')


if __name__ == '__main__':
    main()
