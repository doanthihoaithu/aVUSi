"""
Fig. 3 of the manuscript: DCM heatmaps of one detector on one synthetic series for several
DCM-smoothing windows w (top row), each with the per-timestamp NDCG@k below it (bottom row).
Red boxes mark the ground-truth anomalous (dimension, time) cells.

Ported from MuMSAD_interpretability/2-TimeEval-docker/src/plot_smoothing_dcm.py
(plot_dcm_heatmap_grid_horizonal), which produced the figure originally.

Data: ``settings_six_data/synthetic_batch_999/`` holds the gzipped multivariate labels, anomaly
score and raw dimension-contribution matrix (DCM) of random_black_forest on synthetic_batch_999,
exported from the generated settings_six data. Smoothing uses the same function as the metric
pipeline (3_metric_calculator/utils.py).

Run from the repository root:
    python reproduce_results/plot_dcm_heatmap.py

Output (name records the configuration):
    combined_figures/dcm_heatmap_grid_horizontal_random_black_forest_synthetic_batch_999_w-0-2-5-10_t-3500-4000_ndcg_k-2.pdf
"""
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import manuscript_sync  # noqa: E402,F401  (mirrors every saved figure into the manuscript project)
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from sklearn.metrics._ranking import _ndcg_sample_scores

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(CURRENT_DIR)
sys.path.insert(0, os.path.join(REPO_DIR, '3_metric_calculator'))
from utils import estimate_dimension_contribution_by_anomaly_score_with_a_buffer  # noqa: E402

DATA_DIR = os.path.join(CURRENT_DIR, 'settings_six_data')
OUTPUT_DIR = os.path.join(CURRENT_DIR, 'combined_figures')
FONT_SIZE = 14


def build_figure_path(base_name, ext='pdf', **config_parts):
    """Same naming convention as plot_figures_for_the_paper.py: base_key-v1-v2_key-v.pdf"""
    parts = [base_name]
    for key, value in config_parts.items():
        values = value if isinstance(value, (list, tuple)) else [value]
        parts.append(f'{key}-' + '-'.join(str(v) for v in values))
    return os.path.join(OUTPUT_DIR, '_'.join(parts) + f'.{ext}')


# ── Data ──────────────────────────────────────────────────────────────────────
def load_time_series(detector, series_id, data_dir=DATA_DIR):
    """Anomaly score (T,), per-dimension labels (T, D) and raw DCM (T, D) of one detector/series."""
    series_dir = os.path.join(data_dir, series_id)
    labels = pd.read_csv(os.path.join(series_dir, f'{series_id}.out.multivariate_labels.gz'), header=None)
    score = pd.read_csv(os.path.join(series_dir, detector, f'{series_id}.out.gz'), header=None)
    dcm = pd.read_csv(os.path.join(series_dir, detector, f'{series_id}.out.dimension_contribution.gz'),
                      header=None)
    return score[0].values, labels.values.astype(int), dcm.values


def compute_smoothed_dcm(anomaly_score, dcm, smoothing_window):
    """Score-weighted smoothed DCM, row-normalised to a per-timestamp contribution share.

    The smoothing integrates over 2w+1 points, so raw magnitudes grow with w; normalising each row
    to sum to 1 keeps the panels for different w comparable.
    """
    smoothed = estimate_dimension_contribution_by_anomaly_score_with_a_buffer(
        anomaly_score, dcm, smoothing_window=smoothing_window)
    row_sums = smoothed.sum(axis=1, keepdims=True)
    return np.divide(smoothed, row_sums, out=np.zeros_like(smoothed, dtype=float), where=row_sums != 0)


# ── Drawing ───────────────────────────────────────────────────────────────────
def _find_segments(binary):
    """Contiguous runs of 1 as (start, end) pairs, end inclusive."""
    idx = np.where(binary == 1)[0]
    if len(idx) == 0:
        return []
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.insert(idx[breaks + 1], 0, idx[0])
    ends = np.append(idx[breaks], idx[-1])
    return list(zip(starts, ends))


def _draw_dcm_panel(ax, dcm, labels, x_offset, show_ylabel):
    n_time, n_dims = dcm.shape
    extent = [x_offset - 0.5, x_offset + n_time - 0.5, n_dims - 0.5, -0.5]
    im = ax.imshow(dcm.T, aspect='auto', cmap='viridis', interpolation='nearest', extent=extent)
    for dim in range(n_dims):
        for start, end in _find_segments(labels[:, dim]):
            ax.add_patch(Rectangle((x_offset + start - 0.5, dim - 0.5), end - start + 1, 1,
                                   fill=False, edgecolor='red', linewidth=1.6, zorder=7))
    if show_ylabel:
        ax.set_ylabel('Dimension', fontsize=FONT_SIZE - 5)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.tick_params(axis='both', labelsize=9)
    return im


def _draw_ndcg_panel(ax, dcm, labels, k, x_offset, show_ylabel):
    """Per-timestamp NDCG@k of the DCM ranking against the anomalous dimensions."""
    n_time = dcm.shape[0]
    ndcg_t = _ndcg_sample_scores(labels, dcm, k=k)
    for start, end in _find_segments(labels.max(axis=1)):
        ax.axvspan(x_offset + start - 0.5, x_offset + end + 0.5, color='red', alpha=0.12, zorder=0)
    ax.plot(np.arange(x_offset, x_offset + n_time), ndcg_t, color='C0', linewidth=1.2)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(x_offset - 0.5, x_offset + n_time - 0.5)
    if show_ylabel:
        ax.set_ylabel(f'NDCG@{k}', fontsize=FONT_SIZE - 5)
    ax.tick_params(axis='both', labelsize=9)


def plot_dcm_heatmap_grid_horizontal(detector, series_id, smoothing_windows, start, end, ndcg_k,
                                     save_path, fig_width=6.5):
    """2 rows x len(smoothing_windows) cols: DCM heatmap per w (top), NDCG@k per w (bottom).

    Smoothing runs on the full series, so the window is not truncated at the [start, end) edges.
    """
    anomaly_score, labels, raw_dcm = load_time_series(detector, series_id)
    label_segment = labels[start:end]

    n = len(smoothing_windows)
    col_width = fig_width / n
    heatmap_h, ndcg_h = col_width, col_width * 0.4
    fig, axes = plt.subplots(2, n, figsize=(fig_width, heatmap_h + ndcg_h + 1.4), squeeze=False,
                             sharex='col', sharey='row',
                             gridspec_kw={'height_ratios': [heatmap_h, ndcg_h]})
    fig.subplots_adjust(top=0.72, bottom=0.13, wspace=0.1, hspace=0.1)

    for col_idx, w in enumerate(smoothing_windows):
        dcm_segment = compute_smoothed_dcm(anomaly_score, raw_dcm, w)[start:end]
        heatmap_ax, ndcg_ax = axes[0][col_idx], axes[1][col_idx]
        show_ylabel = col_idx == 0

        im = _draw_dcm_panel(heatmap_ax, dcm_segment, label_segment, start, show_ylabel)
        # colorbar above the heatmap carries the w title
        cbar = fig.colorbar(im, ax=heatmap_ax, orientation='horizontal', location='top', shrink=0.9, pad=0.08)
        cbar.ax.tick_params(labelsize=8)
        plt.setp(cbar.ax.get_xticklabels(), rotation=30, ha='left', rotation_mode='anchor')
        cbar.ax.set_title(f'w={w}', fontsize=FONT_SIZE - 2, fontweight='bold')
        heatmap_ax.set_anchor('NW')
        heatmap_ax.set_box_aspect(1)

        _draw_ndcg_panel(ndcg_ax, dcm_segment, label_segment, ndcg_k, start, show_ylabel)
        hb, nb = heatmap_ax.get_position(), ndcg_ax.get_position()
        ndcg_ax.set_position([hb.x0, nb.y0, hb.width, nb.height])

    fig.supxlabel('Timestamp', fontsize=FONT_SIZE - 2)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Saved: {save_path}')
    plt.close(fig)


if __name__ == '__main__':
    detector = 'random_black_forest'
    series_id = 'synthetic_batch_999'
    smoothing_windows = [0, 2, 5, 10]
    start, end = 3500, 4000
    ndcg_k = 2

    plot_dcm_heatmap_grid_horizontal(
        detector, series_id, smoothing_windows, start, end, ndcg_k,
        save_path=build_figure_path(f'dcm_heatmap_grid_horizontal_{detector}_{series_id}',
                                    w=smoothing_windows, t=[start, end], ndcg_k=ndcg_k),
    )
