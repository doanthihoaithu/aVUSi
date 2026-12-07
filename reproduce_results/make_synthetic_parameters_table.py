"""
Appendix table of the manuscript (tab:parameters_synthetic): parameters used to generate the
Synthetic dataset (settings_six).

Values come from 1_synthetic_data_generator/config/settings_six.yaml, the configuration of the
extended synthsensor generator (github.com/doanthihoaithu/synthsensor, Python/generation/config,
commit 959a986). A few settings are constants of the generator code rather than of the
configuration; they are listed in GENERATOR_CONSTANTS with the place they come from.

Run from the repository root:
    python reproduce_results/make_synthetic_parameters_table.py
Output: reproduce_results/combined_figures/synthetic_parameters_settings_six.tex
"""
import os

from omegaconf import OmegaConf

from manuscript_sync import mirror

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(CURRENT_DIR)
CONFIG_PATH = os.path.join(REPO_DIR, '1_synthetic_data_generator', 'config', 'settings_six.yaml')
OUTPUT_DIR = os.path.join(CURRENT_DIR, 'combined_figures')

# Constants of the generator (synthsensor/Python), not part of the YAML configuration.
GENERATOR_CONSTANTS = {
    'buffer': 100,             # pick_spike_starts_from / pick_segment(..., buffer=100)
    'anomalies_per_action': 3,  # ActionGenerator: number_of_anomalies_options = [3]
}


def _fmt(x):
    return f'{x:g}'


def _range(r):
    return rf'$[{_fmt(r[0])},\;{_fmt(r[1])}]$'


def _slope(r):
    # [-hi, -lo, lo, hi]: the sign is drawn at random, the magnitude uniformly in [lo, hi]
    return rf'$\pm[{_fmt(r[2])},\;{_fmt(r[3])}]$'


def _join(values):
    """'a' if all values are equal, else 'a / b' over the distinct values in order."""
    distinct = list(dict.fromkeys(_fmt(v) if not isinstance(v, str) else v for v in values))
    return ' / '.join(distinct)


def build_rows(cfg):
    ar, sine, pma = cfg['ar_1_process_sensors'], cfg['sine_wave_sensors'], cfg['poisson_moving_average_sensors']
    groups = [ar, sine, pma]
    n_ar, n_sine, n_pma = len(ar['id_list']), len(sine['id_list']), len(pma['id_list'])
    ar_rho = ar['correlated_groups']['group_0']['background_correlated_dict'].values()
    noise_rho = {v for g in groups for grp in g['correlated_groups'].values()
                 for v in grp['noise_cross_correlated_dict'].values()}
    sine_groups = [len(g['ids']) for g in sine['correlated_groups'].values()]
    batch = cfg['num_data_point_per_batch_range']
    b = GENERATOR_CONSTANTS['buffer']

    def per_type(key, fmt=_join):
        return (f'AR(1): {fmt(ar[key])}; sine: {fmt(sine[key])}; '
                f'Poisson MA: {fmt(pma[key])}')

    def per_type_range(key, fmt):
        return (f'AR(1): {_join([fmt(r) for r in ar[key]])}; sine: {_join([fmt(r) for r in sine[key]])}; '
                f'Poisson MA: {_join([fmt(r) for r in pma[key]])}')

    max_spike_len = max(r[1] for g in groups for r in g['spike_length_range_list'])
    drift_durations = {tuple(r) for g in groups for r in g['drift_duration_range_list']}
    assert len(drift_durations) == 1, drift_durations

    return [
        ('section', 'Series'),
        ('Number of generated test series', f"{cfg['num_testing_batches']:,}"),
        ('Number of time steps $n_t$', rf"$[{batch['min']},\;{batch['max']}]$"),
        ('Number of dimensions', f"{cfg['num_sensors']} ({n_ar} AR(1), {n_sine} sine, {n_pma} Poisson MA)"),
        ('Buffer size $n_\\text{buffer}$', str(b)),
        ('section', 'Signal'),
        ('AR(1) autocorrelation', _join(ar['background_phi_list'])),
        ('AR(1) correlation between dimensions', ', '.join(_fmt(v) for v in ar_rho)),
        ('Sine period (time steps)', _join(sine['sine_period_list'])
         + f" ({' / '.join(str(n) for n in sine_groups)} dims)"),
        ('Sine amplitude', _join(sine['sine_amplitude_list'])),
        ('Poisson rate $\\lambda$ / moving-average window', f"{_join(pma['poisson_lambda_list'])} / "
                                                            f"{_join(pma['poisson_k_list'])}"),
        ('section', 'Sensor noise'),
        ('Noise mean', per_type('noise_mean_list')),
        ('Noise std.\\ dev.', per_type('noise_sd_list')),
        ('Noise correlation within a correlated group', _join(sorted(noise_rho))),
        ('section', 'Anomalies'),
        ('Anomalies per injected pattern', str(GENERATOR_CONSTANTS['anomalies_per_action'])),
        ('Spike duration', rf'$[1,\;{max_spike_len}]$'),
        ('Spike amplitude (fraction of noise mean)', per_type_range('spike_magnitude_range_list', _range)),
        ('Drift duration', _range(next(iter(drift_durations)))),
        ('Drift slope', per_type_range('drift_slope_range_list', _slope)),
        ('Anomaly onset time', rf'$[n_\text{{buffer}},\; n_t - n_\text{{buffer}}]$'),
    ]


def to_latex(rows):
    lines = [
        r'\begin{table}[!tbp]',
        r'\centering',
        r'\caption{Parameter settings for synthetic dataset generation.}',
        r'\label{tab:parameters_synthetic}',
        r'\resizebox{\columnwidth}{!}{%',
        r'\begin{tabular}{|l|l|}',
        r'\hline',
        r'\textbf{Parameter name}  & \textbf{Value / Range} \\',
        r'\hline',
    ]
    for name, value in rows:
        if name == 'section':
            lines += [r'\hline', rf'\multicolumn{{2}}{{|l|}}{{\textit{{{value}}}}} \\', r'\hline']
        else:
            lines.append(f'{name} & {value} \\\\')
    lines += [
        r'\hline',
        r'\end{tabular}',
        r'}',
        r'',
        r'\vspace{0.5em}',
        r'\footnotesize',
        r'$[min,\;max]$ indicates that parameters are drawn uniformly within the given limits; '
        r'$\pm[min,\;max]$ indicates a random sign with a magnitude drawn uniformly within the limits. '
        r'Each series receives one injection plan: independent spikes and/or drifts on one or two '
        r'dimensions, correlated spikes and/or drifts on a group of correlated dimensions, or a '
        r'combination of both. The term "signal" indicates the true signal, before sensor noise and '
        r'anomalies are added.',
        r'\end{table}',
    ]
    return '\n'.join(lines).replace('\n\\hline\n\\hline', '\n\\hline') + '\n'


if __name__ == '__main__':
    cfg = OmegaConf.to_container(OmegaConf.load(CONFIG_PATH), resolve=True)
    rows = build_rows(cfg)
    for name, value in rows:
        print(f'{name:45s} {value}')
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = os.path.join(OUTPUT_DIR, f"synthetic_parameters_{cfg['settings_name']}.tex")
    with open(out, 'w') as f:
        f.write(to_latex(rows))
    print(f'Saved: {out}')
    mirror(out)
