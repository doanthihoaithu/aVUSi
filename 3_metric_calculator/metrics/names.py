"""Names of the stored measures: every name carries all the parameters of its measure, in the paper's notation, also
when they are the defaults. Used for the columns written by the metric code (utils.process_metric_results,
recompute_metrics.py), the result CSVs under results/, the model-selection module and the figures.

    VUS_PR-L<L>                   VUS-PR with maximum buffer length L (vus_slope of the config)
    NDCG-k<k>-w<w>                IndepNDCG@k, DCM smoothing window w (w = 0: no smoothing)
    AVUSI-k<k>-w<w>-M<M>-L<L>     aVUSi with M interpretability sensitivity levels, on VUS-PR with buffer L
    AVUSI_AUCPR-k<k>-w<w>-M<M>    the same construction on point-wise AUC-PR (no buffer); older ASD results only
    ADDC-/HARC-k<k>-w<w>-L<L>     arithmetic / harmonic mean of VUS_PR-L<L> and NDCG-k<k>-w<w>

Per-level curve of an aVUSi (vus_pr_list.csv): <AVUSI name>_m_<i> (the i-th sensitivity level m_i) and
<AVUSI name>_VUSi_<i> (VUS-PR of the combined score at m_i; their mean is the aVUSi). Run times: <name>_computation_time.
"""
import re

TIME_SUFFIX = '_computation_time'


def vus_pr_name(L):
    return f'VUS_PR-L{L}'


def ndcg_name(k, w):
    return f'NDCG-k{k}-w{w}'


def avusi_name(k, w, M, L):
    return f'AVUSI-k{k}-w{w}-M{M}-L{L}'


def avusi_aucpr_name(k, w, M):
    return f'AVUSI_AUCPR-k{k}-w{w}-M{M}'


def m_level_column(avusi, i):
    return f'{avusi}_m_{i}'


def vusi_column(avusi, i):
    return f'{avusi}_VUSi_{i}'


_NAME = re.compile(r'^(VUS_PR|NDCG|AVUSI|AVUSI_AUCPR|ADDC|HARC)((?:-[kwML]\d+)*)$')
_BASE_NAMES = {'VUS_PR': 'VUS-PR', 'NDCG': 'NDCG', 'AVUSI': 'aVUSi', 'AVUSI_AUCPR': 'aVUSi(AUC-PR)', 'ADDC': 'AddC',
               'HARC': 'HarC'}


def parse_name(name):
    """'AVUSI-k5-w10-M50-L64' -> ('AVUSI', {'k': 5, 'w': 10, 'M': 50, 'L': 64}); None if not a measure name."""
    match = _NAME.match(name)
    if not match:
        return None
    return match.group(1), {p[0]: int(p[1:]) for p in match.group(2).split('-')[1:]}


def display_name(name):
    """'AVUSI-k5-w10-M50-L64' -> 'aVUSi@5 (w=10, M=50, L=64)'; 'VUS_PR-L64' -> 'VUS-PR (L=64)'."""
    parsed = parse_name(name)
    if parsed is None:
        return name
    kind, params = parsed[0], dict(parsed[1])
    out = _BASE_NAMES[kind] + (f'@{params.pop("k")}' if 'k' in params else '')
    return out + (' (' + ', '.join(f'{p}={v}' for p, v in params.items()) + ')' if params else '')


def short_name(name):
    """Name without the parameters: 'AVUSI-k5-w10-M50-L64' -> 'aVUSi@5'."""
    return display_name(name).split(' (')[0]


# Column names written before 2026-12-10 (scripts/migrate_metric_names.py) -> current names. L is not in them: it is
# the vus_slope the results were computed with (64 for every dataset of the paper).
_LEGACY = [
    (re.compile(r'^FFVUS_PR$'), lambda m, L: vus_pr_name(L)),
    (re.compile(r'^INDEPENDENT_INTERPRETABILITY_NDCG_HIT_K_(\d+)_W_(\d+)_SCORE_WITH_SMOOTHING$'),
     lambda m, L: ndcg_name(int(m[1]), int(m[2]))),
    (re.compile(r'^INTERPRETABILITY_CONDITIONAL_VOLUMN_PR_WITH_NDCG_HIT_K_(\d+)_W_(\d+)_M_(\d+)'
                r'_SCORE_COMBINATION_WITH_SMOOTHING$'), lambda m, L: avusi_name(int(m[1]), int(m[2]), int(m[3]), L)),
    (re.compile(r'^INTERPRETABILITY_CONDITIONAL_AUC_PR_WITH_NDCG_HIT_K_(\d+)_W_(\d+)_M_(\d+)'
                r'_SCORE_COMBINATION_WITH_SMOOTHING$'), lambda m, L: avusi_aucpr_name(int(m[1]), int(m[2]), int(m[3]))),
]


def legacy_to_name(column, L):
    """Current name of a legacy metric column (with or without the run-time suffix); None if not one."""
    suffix = TIME_SUFFIX if column.endswith(TIME_SUFFIX) else ''
    base = column[:len(column) - len(suffix)] if suffix else column
    for pattern, new in _LEGACY:
        match = pattern.match(base)
        if match:
            return new(match, L) + suffix
    return None
