"""Shared constants and paths of the model-selection module (see MODEL_SELECTION_PLAN.md)."""
import os
import sys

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
    # without TranAD, RBF and MTAD-GAT
    'd7': ['cblof', 'auto_encoder', 'copod', 'denoising_auto_encoder', 'encdec_ad', 'hbos', 'omni_anomaly'],
}

# Measure / selector-label names carry every parameter of the measure, in the paper's notation, also when it is the
# default (3_metric_calculator/metrics/names.py): VUS_PR-L<L>, NDCG-k<k>-w<w>, AVUSI-k<k>-w<w>-M<M>-L<L> and the
# derived ADDC- / HARC-k<k>-w<w>-L<L>. Defaults of conf/config.yaml (settings_six): L = 64, k = 5, w = 10, M = 50.
sys.path.append(os.path.join(REPO_DIR, '3_metric_calculator'))  # appended: 3_metric_calculator/utils.py stays hidden
from metrics import names  # noqa: E402
from metrics.names import display_name, parse_name, short_name  # noqa: E402,F401

VUS_L, DEFAULT_K, DEFAULT_W, DEFAULT_M = 64, 5, 10, 50


def vus_pr_name(L=VUS_L):
    return names.vus_pr_name(L)


def ndcg_name(k=DEFAULT_K, w=DEFAULT_W):
    return names.ndcg_name(k, w)


def avusi_name(k=DEFAULT_K, w=DEFAULT_W, M=DEFAULT_M, L=VUS_L):
    return names.avusi_name(k, w, M, L)


VUS_PR = vus_pr_name()

# Label metrics: the paper's measures at the defaults (also the column names in the recomputed results).
LABEL_METRICS = [VUS_PR, ndcg_name(5), avusi_name(5)]

# Extra measures at k = 1 (NDCG@1, aVUSi@1; w = 10, M = 50): measures and selector labels like the three above, but
# read from other files: the paper series from results/settings_six/results.csv (the paper's sweep over k; equal to a
# recomputation to 3e-8), the other series from recompute_metrics.py --grid k1 --series non-paper.
EXTRA_MEASURES = [ndcg_name(1), avusi_name(1)]
MEASURES_ALL = [*LABEL_METRICS, *EXTRA_MEASURES]
# Without DCM smoothing (w = 0), on the top-N mixes and AvgEns only (evaluate_combination.py --no-smoothing):
# name -> (k, is aVUSi)
NOSMOOTH_MEASURES = {ndcg_name(5, 0): (5, False), avusi_name(5, 0): (5, True),
                     ndcg_name(1, 0): (1, False), avusi_name(1, 0): (1, True)}
# Series of an evaluation set; 'paper' = the 973 paper series, the training series of selectors trained without val.
SET_MEMBERS = {'train': ['train'], 'val': ['val'], 'test': ['test'], 'paper': ['train', 'val']}

# Selector labels derived from the measures above (not measures themselves: metrics.csv, the panels and the recomputed
# measures keep the three of LABEL_METRICS). AddC / HarC = arithmetic / harmonic mean of VUS-PR and NDCG@k, the two
# post-hoc combination baselines of the paper (Eq. add_comb_vs_har_comb; HarC = 0 when both are 0); the name has the
# parameters of both measures.
DERIVED_LABELS = {f'{kind}-k{k}-w{DEFAULT_W}-L{VUS_L}': (VUS_PR, ndcg_name(k), mean)
                  for k in (5, 1) for kind, mean in (('ADDC', 'arithmetic'), ('HARC', 'harmonic'))}
# Labels without DCM smoothing (w = 0): NDCG@k, aVUSi@k and AddC@k / HarC@k built from NDCG@k at w = 0. Selector
# labels only: the measures of the evaluation tables stay MEASURES_ALL (w = 0 measures of the top-N mixes:
# evaluate_combination.py --no-smoothing). Values per (series, detector): metrics.csv, from W0_*_METRICS.
NOSMOOTH_LABELS = list(NOSMOOTH_MEASURES)
NOSMOOTH_DERIVED_LABELS = {f'{kind}-k{k}-w0-L{VUS_L}': (VUS_PR, ndcg_name(k, 0), mean)
                           for k in (5, 1) for kind, mean in (('ADDC', 'arithmetic'), ('HARC', 'harmonic'))}
DERIVED_LABELS = {**DERIVED_LABELS, **NOSMOOTH_DERIVED_LABELS}
SELECTOR_LABELS = [*LABEL_METRICS, *EXTRA_MEASURES, *[m for m in DERIVED_LABELS if m not in NOSMOOTH_DERIVED_LABELS],
                   *NOSMOOTH_LABELS, *NOSMOOTH_DERIVED_LABELS]
def label_of(selector):
    """Label a selector was trained on, from its name '<...>_<label>' (the longest known label suffix), or None."""
    return max((m for m in SELECTOR_LABELS if selector.endswith('_' + m)), key=len, default=None)

def combine_measures(a, b, mean):
    """AddC (mean 'arithmetic') or HarC (mean 'harmonic') of an accuracy and an interpretability measure (Series);
    HarC = 0 when both are 0, NaN where either is NaN."""
    if mean == 'arithmetic':
        return (a + b) / 2
    total = a + b
    return (2 * a * b / total.where(total != 0)).fillna(0.0).where(a.notna() & b.notna())


def with_derived_labels(df, derived=None):
    """df with one column per measure -> the same with the derived columns added (name -> (accuracy measure,
    interpretability measure, 'arithmetic' | 'harmonic'); default DERIVED_LABELS), those whose two measures are
    columns of df."""
    df = df.copy()
    for name, (acc, interp, mean) in (DERIVED_LABELS if derived is None else derived).items():
        if acc in df and interp in df:
            df[name] = combine_measures(df[acc], df[interp], mean)
    return df


RECOMPUTED_DIR = os.path.join(REPO_DIR, '2_anomaly_detector', 'results', DATASET, 'recomputed')
PAPER_METRICS = os.path.join(RECOMPUTED_DIR, 'default', 'results.csv')            # 973 paper batches
NON_PAPER_METRICS = os.path.join(RECOMPUTED_DIR, 'default-non-paper', 'results.csv')  # 417 other batches
EXTRA_PAPER_METRICS = os.path.join(REPO_DIR, 'results', DATASET, 'results.csv')         # k = 1 columns, paper series
EXTRA_NON_PAPER_METRICS = os.path.join(RECOMPUTED_DIR, 'k1-non-paper', 'results.csv')    # k = 1, other series
W0_PAPER_METRICS = os.path.join(RECOMPUTED_DIR, 'w0', 'results.csv')                    # w = 0 (k = 5, 1), paper series
W0_NON_PAPER_METRICS = os.path.join(RECOMPUTED_DIR, 'w0-non-paper', 'results.csv')      # w = 0, other series
SERIES_DIR = os.path.join(REPO_DIR, '2_anomaly_detector', 'data', 'mts', DATASET, 'semisupervised')

# Tracked outputs (small CSVs) and gitignored outputs (windows).
OUTPUT_DIR = os.path.join(REPO_DIR, 'results', DATASET, 'model_selection')
WINDOWS_DIR = os.path.join(MODULE_DIR, 'data', DATASET)


def windows_path(window_size):
    return os.path.join(WINDOWS_DIR, f'windows_w{window_size}.npz')
