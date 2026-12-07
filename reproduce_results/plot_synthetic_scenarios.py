"""Fig. 4 and Table 3 of the paper: synthetic scenarios S0-S2 x I0-I4.

Fig. 4 shows the ground truth, three anomaly score sequences (SO, S1, S2) and five
interpretability score sequences (IO, I1-I4) of one synthetic series (T = 200, two anomalies).
Table 3 lists, for every (S, I) pair, VUS-PR, the average interpretability score, the two
trivial combinations (AddC = arithmetic mean, HarC = harmonic mean), VUSi at m = 0 and m = 1,
and aVUSi.

Data: ``synthetic_scenarios_data/synthetic_scenario_data.csv``. The sequences were drawn once
without a fixed seed (see ``generate_scenario_data`` for the recipe), so the saved CSV is the
reference; regenerating with ``--regenerate`` gives different random sequences.
Provenance: copied from the original paper-demo notebook (MuMSAD_interpretability,
``4-MuMSAD-Demo/paper_demo/figures.ipynb``), where I2 and I4 had each other's names and S1 was
not yet min-max normalised. The CSV holds S1 normalised to [0, 1], as used for the paper.

Metric definitions follow ``metrics.interpretability_metrics.AVUSI``, except that the
interpretability score I(t) is given directly instead of being computed from a DCM:
    PS^m = S * I^m, with I^m(t) = I(t) at anomalous t and m elsewhere,
    VUSi^m = VUS-PR(L, round(PS^m, 2)),
    aVUSi = trapezoidal integral of VUSi^m over m in linspace(0, 1, M), M = 50.
VUS-PR uses slope 5 because the series is short (T = 200). With these settings every cell of
Table 3 in the paper is reproduced. Note: ``AVUSI`` in module 3 averages VUSi^m (np.mean)
instead of integrating it (np.trapz); the two differ slightly (e.g. 0.517 vs 0.522).

Run from the repo root:
    python reproduce_results/plot_synthetic_scenarios.py
Outputs (in reproduce_results/combined_figures/):
    synthetic_scenarios.pdf / .png, synthetic_scenarios_metrics.tex, synthetic_scenarios_metrics.csv
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import manuscript_sync  # noqa: E402,F401  (mirrors every saved figure into the manuscript project)
import matplotlib.gridspec as gridspec

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, '3_metric_calculator'))
from metrics.ffvus.vus_torch import VUSTorch  # noqa: E402

DATA_PATH = os.path.join(CURRENT_DIR, 'synthetic_scenarios_data', 'synthetic_scenario_data.csv')
OUTPUT_DIR = os.path.join(CURRENT_DIR, 'combined_figures')

VUS_SLOPE = 5
N_SENSITIVITY_LEVELS = 50  # M

SCORE_IDS = ['so', 's1', 's2']
INTERP_IDS = ['io', 'i1', 'i2', 'i3', 'i4']
ANOMALY_REGIONS = [(40, 60), (140, 160)]

# Rows highlighted in Table 3: trivial combinations (red) vs aVUSi (green).
HIGHLIGHTED_INTERP = ('i2', 'i4')


# ── Data ──────────────────────────────────────────────────────────────────────
def generate_scenario_data(length: int = 200, seed: int | None = None) -> pd.DataFrame:
    """Recipe used to create the saved CSV (originally run without a seed)."""
    rng = np.random.default_rng(seed)
    (s1, e1), (s2, e2) = ANOMALY_REGIONS
    label = np.zeros(length)
    label[s1:e1] = 1
    label[s2:e2] = 1

    score_so = label.copy()
    score_s1 = rng.random(length) * 0.3
    buffer, shift = 5, 10
    b_s1, b_e1 = max(0, s1 - buffer), min(length, e1 + buffer)
    score_s1[b_s1 + shift:b_e1 + shift] += rng.uniform(0.7, 1.0, size=b_e1 - b_s1)
    b_s2, b_e2 = max(0, s2 + buffer), min(length, e2 - buffer)
    score_s1[b_s2 - shift:b_e2 - shift] += rng.uniform(0.5, 0.8, size=b_e2 - b_s2)
    score_s1 = (score_s1 - score_s1.min()) / (score_s1.max() - score_s1.min())
    score_s2 = rng.random(length)

    interp_io = label.copy()
    interp_i1 = np.zeros(length)
    interp_i1[s1:e1], interp_i1[s2:e2] = 1.0, 0.5
    interp_i2 = np.zeros(length)
    interp_i2[s1:e1] = sorted(rng.choice([0.0, 0.3, 0.7, 1.0], size=e1 - s1))
    interp_i2[s2:e2] = sorted(rng.choice([0.0, 0.3, 0.7, 1.0], size=e2 - s2), reverse=True)
    interp_i3 = np.zeros(length)
    interp_i3[s1:e1], interp_i3[s2:e2] = 0.3, 0.5
    interp_i4 = np.zeros(length)
    interp_i4[s1:e1], interp_i4[s2:e2] = 1.0, 0.0

    df = pd.DataFrame({'label': label,
                       'anomaly_score_so': score_so, 'anomaly_score_s1': score_s1, 'anomaly_score_s2': score_s2,
                       'interpretability_score_io': interp_io, 'interpretability_score_i1': interp_i1,
                       'interpretability_score_i2': interp_i2, 'interpretability_score_i3': interp_i3,
                       'interpretability_score_i4': interp_i4})
    df.index.name = 'timestamp'
    return df


# ── Metrics ───────────────────────────────────────────────────────────────────
def vus_pr(label: np.ndarray, score: np.ndarray, slope: int = VUS_SLOPE) -> float:
    value, _ = VUSTorch(slope_size=slope, device='cpu').compute(
        torch.from_numpy(label.astype(np.float64)),
        torch.from_numpy(np.round(score, decimals=2).astype(np.float64)))
    return value[0].item()


def vusi_curve(label, score, interp, n_levels: int = N_SENSITIVITY_LEVELS):
    m_values = np.linspace(0, 1, n_levels)
    curve = []
    for m in m_values:
        interp_m = np.where(label == 1, interp, m)
        curve.append(vus_pr(label, score * interp_m))
    return m_values, np.array(curve)


def compute_scenario_metrics(df: pd.DataFrame) -> pd.DataFrame:
    label = df['label'].to_numpy()
    rows = []
    for s_id in SCORE_IDS:
        score = df[f'anomaly_score_{s_id}'].to_numpy()
        acc = vus_pr(label, score)
        for i_id in INTERP_IDS:
            interp = df[f'interpretability_score_{i_id}'].to_numpy()
            avg_interp = float(interp[label == 1].mean())
            m_values, curve = vusi_curve(label, score, interp)
            rows.append({'S': s_id.upper(), 'I': i_id.upper(),
                         'VUS_PR': acc, 'AvgInterp': avg_interp,
                         'AddC': (acc + avg_interp) / 2,
                         'HarC': 0.0 if acc + avg_interp == 0 else 2 * acc * avg_interp / (acc + avg_interp),
                         'VUSi_m0': curve[0], 'VUSi_m1': curve[-1],
                         'aVUSi': float(np.trapz(curve, m_values))})
    return pd.DataFrame(rows)


# ── Table 3 ───────────────────────────────────────────────────────────────────
def _scenario_name(name: str) -> str:
    return f'\\textbf{{{name}}}' if name.endswith('O') else name


def write_metrics_table(metrics: pd.DataFrame, path: str) -> None:
    """Write Table 3 in the layout used by tables/synthetic_scenarios_metrics.tex."""
    header = r"""\begin{threeparttable}
\resizebox{\columnwidth}{!}{%
\footnotesize
\begin{tabular}{|c|c|c|c|c|cc|cc|c|}
\hline
\multicolumn{3}{|c|}{\footnotesize Scenario} &
\footnotesize\multirowcell{2}{VUS-\\PR} &
\footnotesize\multirowcell{2}{Avg.\\Interp.\tnote{(*)}} &
\footnotesize\multirowcell{2}{AddC} &
\footnotesize\multirowcell{2}{HarC} &
\footnotesize\multirowcell{2}{VUSi\\m=0} &
\footnotesize\multirowcell{2}{VUSi\\m=1} &
\footnotesize\multirowcell{3}{\textbf{a}\\ \textbf{VUSi}} \\
\cline{1-3}
\multirowcell{2}{No.}&\multirowcell{2}{S}&\multirowcell{2}{I}&&&&&&& \\
\cline{4-9}
&&&\multicolumn{2}{c|}{\cellcolor{gray!20}\textit{Independent Measures}}&\multicolumn{2}{c|}{\textit{\cellcolor{gray!20}Trivial Combinations}}&\multicolumn{2}{c|}{\textit{\cellcolor{gray!20}Boundary Cases}}& \\
\hline
"""
    footer = r"""\hline
\end{tabular}
%
}
\begin{tablenotes}
    \footnotesize
   \item[(*)] The average of interpretability scores over anomalous timestamps only.
\end{tablenotes}
\end{threeparttable}
"""
    lines = []
    for idx, row in metrics.iterrows():
        highlight = row['I'].lower() in HIGHLIGHTED_INTERP

        def cell(value, color=None):
            text = f'{value:.2f}'
            return f'\\cellcolor{{{color}!20}}{text}' if (highlight and color) else text

        lines.append(' & '.join([
            str(idx), _scenario_name(row['S']), _scenario_name(row['I']),
            cell(row['VUS_PR']), cell(row['AvgInterp']),
            cell(row['AddC'], 'red'), cell(row['HarC'], 'red'),
            cell(row['VUSi_m0']), cell(row['VUSi_m1']), cell(row['aVUSi'], 'green'),
        ]) + ' \\\\')
        if row['I'] == INTERP_IDS[-1].upper() and row['S'] != SCORE_IDS[-1].upper():
            lines.append('\\hline')
    with open(path, 'w') as f:
        f.write(header + '\n'.join(lines) + '\n' + footer)
    manuscript_sync.mirror(path)


# ── Fig. 4 ────────────────────────────────────────────────────────────────────
C_GT, C_S, C_I = 'blue', 'red', 'green'
C_ANOMALY, C_PARTIAL = '#E24B4A', 'orange'
FONT_SIZE = 14
SCORE_STYLES = {'so': ('-', 2.2), 's1': ('--', 1.4), 's2': (':', 1.4)}
INTERP_STYLES = {'io': ('-', 2.2), 'i1': ('-', 1.4), 'i2': ('-.', 1.4), 'i3': ('--', 1.4), 'i4': (':', 1.6)}


def _style_panel(ax, label, color, bold=False, last=False, length=200):
    for s, e in ANOMALY_REGIONS:
        ax.axvspan(s - 1, e, color=C_ANOMALY, alpha=0.10, zorder=0)
        for x in (s - 1, e):
            ax.axvline(x, color=C_ANOMALY, lw=0.6, ls='--', alpha=0.6, zorder=1)
    ax.set_xlim(0, length)
    ax.set_ylim(-0.08, 1.12)
    ax.set_yticks([0, 1])
    ax.tick_params(axis='y', labelsize=FONT_SIZE - 5, length=2)
    ax.tick_params(axis='x', bottom=last, labelbottom=last, labelsize=FONT_SIZE - 5)
    ax.set_ylabel(label, color=color, fontsize=FONT_SIZE + 2, rotation=0, ha='right', va='center',
                  fontweight='bold' if bold else 'normal', labelpad=12)
    for sp in ax.spines.values():
        sp.set_color('#bbbbbb')
        sp.set_linewidth(0.6)


def _box(color, fill):
    return dict(boxstyle='round,pad=0.3', fc=fill, ec=color, lw=0.8)


def plot_scenarios(df: pd.DataFrame, save_path: str | None = None) -> plt.Figure:
    t = df.index.to_numpy()
    length = len(t)
    fig = plt.figure(figsize=(8.7, 7.2))
    outer = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[1, 3, 5], hspace=0.45)
    ax_gt = fig.add_subplot(outer[0])
    g_s = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[1], hspace=0.08)
    g_i = gridspec.GridSpecFromSubplotSpec(5, 1, subplot_spec=outer[2], hspace=0.08)
    axes_s = [fig.add_subplot(g_s[k], sharex=ax_gt) for k in range(3)]
    axes_i = [fig.add_subplot(g_i[k], sharex=ax_gt) for k in range(5)]

    ax_gt.plot(t, df['label'], color=C_GT, lw=2.2)
    _style_panel(ax_gt, 'GT', C_GT, bold=True, length=length)
    for k, (s, e) in enumerate(ANOMALY_REGIONS):
        ax_gt.text((s + e) / 2, 1.22, f'Anomaly {k + 1}', ha='center', va='bottom', fontsize=FONT_SIZE + 1,
                   fontweight='bold', bbox=_box(C_ANOMALY, '#fce8e8'))

    for ax, s_id in zip(axes_s, SCORE_IDS):
        ls, lw = SCORE_STYLES[s_id]
        ax.plot(t, df[f'anomaly_score_{s_id}'], color=C_S, ls=ls, lw=lw)
        _style_panel(ax, s_id.upper(), C_S, bold=s_id.endswith('o'), length=length)
    axes_s[0].set_title('Anomaly scores', color=C_S, fontsize=FONT_SIZE + 1, fontweight='bold')

    for ax, i_id in zip(axes_i, INTERP_IDS):
        ls, lw = INTERP_STYLES[i_id]
        ax.plot(t, df[f'interpretability_score_{i_id}'], color=C_I, ls=ls, lw=lw)
        _style_panel(ax, i_id.upper(), C_I, bold=i_id.endswith('o'), last=(i_id == INTERP_IDS[-1]), length=length)
    axes_i[0].set_title('Interpretability scores', color=C_I, fontsize=FONT_SIZE + 1, fontweight='bold')
    axes_i[-1].set_xlabel('Timestamp', fontsize=FONT_SIZE + 2)

    (s1, e1), (s2, e2) = ANOMALY_REGIONS
    arrow = dict(arrowstyle='->', lw=1.0)
    # Fully interpretable (IO)
    axes_i[0].annotate('Fully Interpretable', xy=(e1 + 1, 0.5), xytext=(e1 + 6, 0.5), va='center',
                       fontsize=FONT_SIZE - 2, color=C_I, bbox=_box(C_I, '#EEF7EE'),
                       arrowprops=dict(arrow, color=C_I))
    # Partially interpretable (I1 second anomaly, I2 both, I3 both)
    ax_p = axes_i[2]
    text_xy = (100, 0.5)
    ax_p.text(*text_xy, 'Partially Interpretable', ha='center', va='center', fontsize=FONT_SIZE - 2,
              color=C_PARTIAL, bbox=_box(C_PARTIAL, '#FFF5EE'), zorder=5)
    targets = [(axes_i[1], (s2, 0.5)), (axes_i[2], (e1 + 1, 0.8)), (axes_i[2], (s2, 0.5)),
               (axes_i[3], (e1 + 1, 0.3)), (axes_i[3], (s2, 0.5))]
    for ax_t, (x, y) in targets:
        ax_t.annotate('', xy=(x, y), xycoords='data', xytext=text_xy, textcoords=ax_p.transData,
                      arrowprops=dict(arrow, color=C_PARTIAL, connectionstyle='arc3,rad=0.25',
                                      shrinkA=0, shrinkB=2), zorder=4)
    # Totally missed (I4 second anomaly)
    axes_i[4].annotate('Totally Missed', xy=(e2 + 1, 0.4), xytext=(e2 + 6, 0.4), va='center',
                       fontsize=FONT_SIZE - 2, color=C_ANOMALY, bbox=_box(C_ANOMALY, '#fce8e4'),
                       arrowprops=dict(arrow, color=C_ANOMALY))

    if save_path is not None:
        fig.savefig(f'{save_path}.pdf', bbox_inches='tight', dpi=300)
        fig.savefig(f'{save_path}.png', bbox_inches='tight', dpi=300)
        print(f'Saved: {save_path}.pdf and {save_path}.png')
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--regenerate', action='store_true',
                        help='draw new random sequences (with --seed) instead of using the saved CSV')
    parser.add_argument('--seed', type=int, default=None)
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = generate_scenario_data(seed=args.seed) if args.regenerate else pd.read_csv(DATA_PATH, index_col=0)

    metrics = compute_scenario_metrics(df)
    metrics.to_csv(os.path.join(OUTPUT_DIR, 'synthetic_scenarios_metrics.csv'), index_label='No')
    write_metrics_table(metrics, os.path.join(OUTPUT_DIR, 'synthetic_scenarios_metrics.tex'))
    print(metrics.round(2).to_string())

    plot_scenarios(df, save_path=os.path.join(OUTPUT_DIR, 'synthetic_scenarios'))


if __name__ == '__main__':
    main()
