"""Shared constants and paths of the model-selection module (see MODEL_SELECTION_PLAN.md)."""
import os

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(MODULE_DIR)
DATASET = 'settings_six'

# Class order of the selectors (class i = DETECTORS[i]); same order as mts_supported_detectors in conf/ and as
# 3-MSAD utils/config.py. Ties in a label are broken towards the lower index.
DETECTORS = ['cblof', 'auto_encoder', 'copod', 'denoising_auto_encoder', 'encdec_ad',
             'hbos', 'omni_anomaly', 'random_black_forest', 'tran_ad', 'mtad_gat']

# Named detector subsets: the classes of the reduced selectors (extract_train_subset.py, train_deep.py --train-subset)
# and the AvgEns/Oracle over them (evaluate_combination.py avgens_<name>, plot_selection_boxplots.py --subset).
DETECTOR_SUBSETS = {
    'd5': ['auto_encoder', 'encdec_ad', 'hbos', 'random_black_forest', 'tran_ad'],
    # 'no dominant': without TranAD, RBF and AE (the most frequent labels); of the 21 sets of 5 of the other 7
    # detectors, the one whose smallest train class is the largest over the three labels (60 series, max/min <= 4.2)
    'd5nd': ['cblof', 'copod', 'denoising_auto_encoder', 'encdec_ad', 'omni_anomaly'],
}

# Label metric short name -> column in the recomputed results (defaults k = 5, w = 10, M = 50).
LABEL_METRICS = {
    'VUS_PR': 'FFVUS_PR',
    'NDCG': 'INDEPENDENT_INTERPRETABILITY_NDCG_HIT_K_5_W_10_SCORE_WITH_SMOOTHING',
    'AVUSI': 'INTERPRETABILITY_CONDITIONAL_VOLUMN_PR_WITH_NDCG_HIT_K_5_W_10_M_50_SCORE_COMBINATION_WITH_SMOOTHING',
}

RECOMPUTED_DIR = os.path.join(REPO_DIR, '2_anomaly_detector', 'results', DATASET, 'recomputed')
PAPER_METRICS = os.path.join(RECOMPUTED_DIR, 'default', 'results.csv')            # 973 paper batches
NON_PAPER_METRICS = os.path.join(RECOMPUTED_DIR, 'default-non-paper', 'results.csv')  # 417 other batches
SERIES_DIR = os.path.join(REPO_DIR, '2_anomaly_detector', 'data', 'mts', DATASET, 'semisupervised')

# Tracked outputs (small CSVs) and gitignored outputs (windows).
OUTPUT_DIR = os.path.join(REPO_DIR, 'results', DATASET, 'model_selection')
WINDOWS_DIR = os.path.join(MODULE_DIR, 'data', DATASET)


def windows_path(window_size):
    return os.path.join(WINDOWS_DIR, f'windows_w{window_size}.npz')
