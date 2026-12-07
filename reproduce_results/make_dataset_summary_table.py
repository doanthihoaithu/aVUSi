"""
Table 2 of the manuscript (tab:datasets): number of test series, number of dimensions, average
series length, average anomaly length (AL) and average anomaly ratio (AR) per dataset.

Inputs: results/<dataset>/series_information.csv (one row per test series) and the number of
sensors in conf/config.yaml.example. Averages are taken over series; lengths are rounded to the
nearest integer and AR to two decimals.

Run from the repository root:
    python reproduce_results/make_dataset_summary_table.py
Output: reproduce_results/combined_figures/dataset_summary_datasets-settings_six-smd-asd.tex
"""
import os

import pandas as pd
from omegaconf import OmegaConf

from manuscript_sync import mirror

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(CURRENT_DIR)
OUTPUT_DIR = os.path.join(CURRENT_DIR, 'combined_figures')

# dataset key -> (display name with citation, domain)
DATASETS = {
    'settings_six': ('Synthetic', 'Sensor'),
    'smd': (r'SMD~\cite{Su_omni_anomaly_gru_autoencoder}', 'Server Machine'),
    'asd': (r'ASD~\cite{Li2021_ips_for_interpretability}', 'Application Server'),
}


def summarise(dataset):
    info = pd.read_csv(os.path.join(REPO_DIR, 'results', dataset, 'series_information.csv'))
    return {
        'n_series': len(info),
        'avg_length': info['length'].mean(),
        'avg_al': info['anomaly_avg_length'].mean(),
        'avg_ar_pct': 100 * info['anomaly_ratio'].mean(),
    }


def to_latex(rows):
    lines = [
        r'\begin{table}[!tbp]',
        r'\centering',
        r'\caption{Summary of datasets (\textbf{AL}: \textbf{A}nomaly \textbf{L}ength, '
        r'\textbf{AR}: \textbf{A}nomaly \textbf{R}atio).}',
        r'\label{tab:datasets}',
        r'\resizebox{\columnwidth}{!}{%',
        r'\begin{tabular}{llllrll}',
        r'\toprule',
        r'\textbf{Dataset} & \textbf{Domain} & \textbf{\multirowcell{2}{\# Test\\Subsets}} & '
        r'\textbf{\# Dim.} & \textbf{\multirowcell{2}{\# Avg. \\Length}} & '
        r'\textbf{\multirowcell{2}{\# Avg. \\AL}} & \textbf{\multirowcell{2}{Avg. \\AR(\%)}} \\',
        r'&&&&&& \\',
        r'\midrule',
    ]
    for name, domain, n_dims, s in rows:
        lines.append(f"{name} & {domain} & {s['n_series']} & {n_dims} & {round(s['avg_length']):,} & "
                     f"{round(s['avg_al'])} & {s['avg_ar_pct']:.2f} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}', r'}', r'\end{table}']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    config = OmegaConf.load(os.path.join(REPO_DIR, 'conf', 'config.yaml.example'))
    rows = []
    for dataset, (name, domain) in DATASETS.items():
        s = summarise(dataset)
        n_dims = config.datasets[dataset].n_sensors
        rows.append((name, domain, n_dims, s))
        print(f"{dataset}: {s['n_series']} series, {n_dims} dims, length {s['avg_length']:.2f}, "
              f"AL {s['avg_al']:.2f}, AR {s['avg_ar_pct']:.2f}%")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = os.path.join(OUTPUT_DIR, f"dataset_summary_datasets-{'-'.join(DATASETS)}.tex")
    with open(out, 'w') as f:
        f.write(to_latex(rows))
    print(f'Saved: {out}')
    mirror(out)
