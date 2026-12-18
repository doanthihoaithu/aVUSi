"""Shared figure style of the detectors: one colour and one marker per algorithm, used by every figure that draws a line
or a marker per detector (reproduce_results/, 4_model_selection/). The table in AGENTS.md ("Detector colours") lists the
same values; tests/test_plot_style.py checks that the two agree, so change both together.

Box plots keep the paper's role colours instead (grey detectors, orange AvgEns, white Oracle).
"""

# Order of the paper's figures (based_detector_map in reproduce_results/plot_figures_for_the_paper.py, AvgEns last).
DETECTOR_ORDER = ['hbos', 'denoising_auto_encoder', 'cblof', 'random_black_forest', 'auto_encoder', 'tran_ad',
                  'omni_anomaly', 'mtad_gat', 'copod', 'encdec_ad', 'avg_ens']

DETECTOR_LABELS = {'hbos': 'HBOS', 'denoising_auto_encoder': 'DAE', 'cblof': 'CBLOF', 'random_black_forest': 'RBF',
                   'auto_encoder': 'AE', 'tran_ad': 'TranAD', 'omni_anomaly': 'OmniAno.', 'mtad_gat': 'MTAD-GAT',
                   'copod': 'COPOD', 'encdec_ad': 'EncDec', 'avg_ens': 'AvgEns'}

DETECTOR_COLORS = {'hbos': '#1f77b4', 'denoising_auto_encoder': '#2ca02c', 'cblof': '#d62728',
                   'random_black_forest': '#17becf', 'auto_encoder': '#9467bd', 'tran_ad': '#8c564b',
                   'omni_anomaly': '#e377c2', 'mtad_gat': '#7f7f7f', 'copod': '#bcbd22', 'encdec_ad': '#b33c00',
                   'avg_ens': '#ff7f0e'}

DETECTOR_MARKERS = {'hbos': 'o', 'denoising_auto_encoder': 's', 'cblof': '^', 'random_black_forest': 'D',
                    'auto_encoder': 'p', 'tran_ad': 'h', 'omni_anomaly': 'v', 'mtad_gat': '<', 'copod': '>',
                    'encdec_ad': '*', 'avg_ens': 'X'}
