"""
Fig. 1 (a) + (b) of the manuscript, the motivating example on synthetic_batch_999:
  (a) the 10 dimensions of the MTS with their dimension-wise anomaly labels shaded,
  (b) the univariate ground truth GT, then for each detector its anomaly score sequence S (red)
      and interpretability score sequence I (green; per-timestamp NDCG@k of the smoothed DCM).
Panel (c), the measure table, is plot_metrics_for_a_single_time_series() in
"plot_figures_for_the_paper.py". The three panels are assembled in draw.io (avusi-motivation.pdf).

Ported from MuMSAD_interpretability/4-MuMSAD-Demo/paper_demo/plot_figures_for_the paper.py
(plot_batch_df_and_detector_scores). Unlike the original, the MTS and labels are read without a
header row, so the first timestamp is no longer dropped and all sequences stay aligned.

Data: settings_six_data/synthetic_batch_999/ (MTS, multivariate labels, and the score + raw DCM of
each detector), gzipped extracts of the generated settings_six data.

Run from the repository root:
    python reproduce_results/plot_motivating_example.py
"""
import os
from math import gcd

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import manuscript_sync  # noqa: E402,F401  (mirrors every saved figure into the manuscript project)
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy.special import softmax
from sklearn.metrics._ranking import _ndcg_sample_scores

from plot_dcm_heatmap import DATA_DIR, build_figure_path, load_time_series
from plot_dcm_heatmap import estimate_dimension_contribution_by_anomaly_score_with_a_buffer

DETECTOR_LABELS = {'denoising_auto_encoder': 'DAE', 'random_black_forest': 'RBF', 'tran_ad': 'TranAD'}
C_GT, C_S, C_I = 'blue', 'red', 'green'
SHORT_ANOMALY_LEN = 20  # shorter anomalies are drawn solid red and widened so they stay visible


def load_mts(series_id, data_dir=DATA_DIR):
    """(T, D) sensor values and the (T,) univariate label of one series."""
    mts = pd.read_csv(os.path.join(data_dir, series_id, f'{series_id}.out.gz'), header=None)
    return mts.iloc[:, :-1].values, mts.iloc[:, -1].values.astype(int)


def interpretability_score(anomaly_score, raw_dcm, labels, smoothing_window, ndcg_k):
    """Per-timestamp NDCG@k of the score-weighted smoothed DCM (softmax-normalised per timestamp)."""
    dcm = estimate_dimension_contribution_by_anomaly_score_with_a_buffer(
        anomaly_score.reshape(-1, 1), raw_dcm, smoothing_window=smoothing_window)
    return _ndcg_sample_scores(labels, softmax(dcm, axis=1), k=ndcg_k)


def _segments(binary):
    changes = np.diff(np.concatenate([[0], binary, [0]]))
    return zip(np.where(changes == 1)[0], np.where(changes == -1)[0])


def _shade_dimension_anomalies(ax, label, min_width):
    long_mask = np.zeros(len(label), dtype=bool)
    for s, e in _segments(label):
        if e - s < SHORT_ANOMALY_LEN:
            x0, x1 = s - 0.5, e - 0.5
            if x1 - x0 < min_width:
                mid = (x0 + x1) / 2
                x0, x1 = mid - min_width / 2, mid + min_width / 2
            ax.axvspan(x0, x1, color='red', alpha=1.0, edgecolor='none', linewidth=0)
        else:
            long_mask[s:e] = True
    ax.fill_between(np.arange(len(label)), 0, 1, where=long_mask, color='red', alpha=0.5,
                    transform=ax.get_xaxis_transform(), edgecolor='none', linewidth=0)


def _style(ax, bottom=False):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(top=False, bottom=bottom, left=False, right=False, labelleft=False, labelbottom=bottom)
    if bottom:
        ax.spines['bottom'].set_visible(True)


def plot_mts_and_detector_scores(series_id, detectors, smoothing_window, ndcg_k, save_path):
    values, gt = load_mts(series_id)
    n_time, n_dims = values.shape
    t = np.arange(n_time)

    scores, interp = {}, {}
    for det in detectors:
        score, labels, raw_dcm = load_time_series(det, series_id)  # labels: (T, D), same for every detector
        scores[det] = score
        interp[det] = interpretability_score(score, raw_dcm, labels, smoothing_window, ndcg_k)

    # left: one row per dimension; right: GT + (S, I) per detector. The LCM grid gives equal row
    # heights within each column.
    n_left, n_right = n_dims, 1 + 2 * len(detectors)
    n_total = n_left * n_right // gcd(n_left, n_right)
    per_left, per_right = n_total // n_left, n_total // n_right
    fig = plt.figure(figsize=(10, max(n_left, n_right) * 0.4))
    gs = GridSpec(n_total, 2, figure=fig, hspace=0.08, wspace=0.1)

    axes_left = []
    for d in range(n_dims):
        ax = fig.add_subplot(gs[d * per_left:(d + 1) * per_left, 0], sharex=axes_left[0] if axes_left else None)
        ax.plot(t, values[:, d], color='black', linewidth=0.3)
        ax.set_ylabel(f'D{d}', fontsize=8, rotation=90, labelpad=5, va='center')
        _shade_dimension_anomalies(ax, labels[:, d], min_width=0.005 * n_time)
        _style(ax)
        ax.set_xlim(0, n_time - 1)
        axes_left.append(ax)
    _style(axes_left[-1], bottom=True)
    axes_left[-1].set_xlabel('Timestamp', fontsize=9)

    rows = [('GT', C_GT, gt)]
    for det in detectors:
        rows += [(f'S\n{DETECTOR_LABELS[det]}', C_S, scores[det]),
                 (f'I\n{DETECTOR_LABELS[det]}', C_I, interp[det])]
    axes_right = []
    for j, (ylabel, color, series) in enumerate(rows):
        ax = fig.add_subplot(gs[j * per_right:(j + 1) * per_right, 1], sharex=axes_left[0])
        ax.plot(t[:len(series)], series, color=color, linewidth=0.5 if j == 0 else 0.8)
        ax.fill_between(t, 0, 1, where=gt == 1, color='red', alpha=0.2,
                        transform=ax.get_xaxis_transform(), edgecolor='none', linewidth=0)
        ax.set_ylabel(ylabel, fontsize=8, rotation=90, labelpad=5 if j == 0 else 10, va='center', color=color)
        ax.set_yticks([])
        _style(ax)
        axes_right.append(ax)
    _style(axes_right[-1], bottom=True)
    axes_right[-1].set_xlabel('Timestamp', fontsize=9)

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f'Saved: {save_path}')
    plt.close(fig)


if __name__ == '__main__':
    series_id = 'synthetic_batch_999'
    detectors = ['denoising_auto_encoder', 'random_black_forest', 'tran_ad']
    smoothing_window, ndcg_k = 10, 5

    plot_mts_and_detector_scores(
        series_id, detectors, smoothing_window, ndcg_k,
        save_path=build_figure_path(f'motivating_example_mts_and_scores_{series_id}',
                                    detectors=detectors, w=smoothing_window, ndcg_k=ndcg_k),
    )
