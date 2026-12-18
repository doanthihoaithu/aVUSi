"""
NDCG@k over a (k, w) grid next to VUS-PR, and the label distribution of a detector pool under every base and combined
measure of that grid.

Inputs: the NDCG-only recompute (`recompute_metrics.py --grid ndcg-kw --no-vus-pr`, paper and non-paper series,
k = 1..5, w = 0, 2, 4, 6, 8, 10) and VUS-PR from metrics.csv (it depends on neither k nor w).

    python 4_model_selection/build_ndcg_kw.py                      # pool without TranAD, RBF, MTAD-GAT
    python 4_model_selection/build_ndcg_kw.py --exclude            # all 10 detectors

Outputs (results/settings_six/model_selection/):
    metrics_ndcg_kw.csv                    per (series, set, algorithm): VUS_PR-L64 and, for every (k, w) of the grid,
                                           NDCG-k<k>-w<w>, ADDC-k<k>-w<w>-L64 and HARC-k<k>-w<w>-L64
    label_distribution_<pool>_ndcg_kw.csv  per (set, measure, detector): number of series whose label is that detector,
                                           and the number of series with a tie at the top; measures: VUS_PR-L64 and,
                                           for every (k, w), NDCG-k<k>-w<w>, ADDC-k<k>-w<w>-L64, HARC-k<k>-w<w>-L64

Label of a series = the detector of the pool with the highest value; ties go to the first in common.DETECTORS (as
build_labels.py). AddC / HarC = arithmetic / harmonic mean of VUS-PR and NDCG@k (HarC = 0 when both are 0).
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DETECTORS, OUTPUT_DIR, RECOMPUTED_DIR, VUS_L, VUS_PR, ndcg_name,  # noqa: E402
                    with_derived_labels)

KS, WS = range(1, 6), range(0, 11, 2)
GRID = [(k, w) for k in KS for w in WS]
DEFAULT_EXCLUDE = ['tran_ad', 'random_black_forest', 'mtad_gat']
SETS = {'train': ['train'], 'val': ['val'], 'paper': ['train', 'val'], 'test': ['test']}


def load_table():
    """metrics_ndcg_kw: VUS-PR from metrics.csv joined with the NDCG grid of the paper and non-paper recomputes."""
    base = pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics.csv'), usecols=['series', 'set', 'algorithm', VUS_PR])
    parts = []
    for sub in ('ndcg-kw', 'ndcg-kw-non-paper'):
        df = pd.read_csv(os.path.join(RECOMPUTED_DIR, sub, 'results.csv'))
        df['series'] = df.test_batch_id.str.replace(r'\.out$', '', regex=True)
        parts.append(df[['series', 'algorithm', *[ndcg_name(k, w) for k, w in GRID]]])
    ndcg = pd.concat(parts, ignore_index=True)
    table = base.merge(ndcg, on=['series', 'algorithm'], how='left', validate='one_to_one')
    missing = table[[ndcg_name(k, w) for k, w in GRID]].isna().any(axis=1)
    if missing.any():
        print(f'warning: {missing.sum()} (series, algorithm) rows without the full NDCG grid')
    return table


def with_combined(table):
    """Add AddC / HarC of VUS-PR and NDCG@k for every (k, w) of the grid (the formula of common.with_derived_labels)."""
    return with_derived_labels(table, {f'{kind}-k{k}-w{w}-L{VUS_L}': (VUS_PR, ndcg_name(k, w), mean)
                                       for k, w in GRID for kind, mean in (('ADDC', 'arithmetic'),
                                                                           ('HARC', 'harmonic'))})


def label_distribution(table, pool, measures):
    rows = []
    for set_name, members in SETS.items():
        sub = table[table.set.isin(members) & table.algorithm.isin(pool)]
        if sub.empty:
            continue
        for m in measures:
            wide = sub.pivot(index='series', columns='algorithm', values=m)[pool]  # column order = tie order
            best = wide.max(axis=1)
            ties = int((wide.eq(best, axis=0).sum(axis=1) > 1).sum())
            counts = wide.idxmax(axis=1).value_counts().reindex(pool, fill_value=0)
            rows += [{'set': set_name, 'n_series': len(wide), 'measure': m, 'detector': d, 'count': int(c),
                      'n_tied_series': ties} for d, c in counts.items()]
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exclude', nargs='*', default=DEFAULT_EXCLUDE, choices=DETECTORS,
                   help='detectors left out of the pool (default: TranAD, RBF, MTAD-GAT; none: all 10)')
    p.add_argument('--pool-name', help='name of the pool in the file name (default: d<number of detectors>)')
    args = p.parse_args(argv)

    table = with_combined(load_table())
    path = os.path.join(OUTPUT_DIR, 'metrics_ndcg_kw.csv')
    table.to_csv(path, index=False)
    print(f'{len(table)} rows ({table.series.nunique()} series, {table.algorithm.nunique()} algorithms) -> '
          f'{os.path.relpath(path)}')

    pool = [d for d in DETECTORS if d not in args.exclude]
    pool_name = args.pool_name or f'd{len(pool)}'
    measures = [VUS_PR, *[f'{kind}-k{k}-w{w}{suffix}' for kind, suffix in (('NDCG', ''), ('ADDC', f'-L{VUS_L}'),
                                                                            ('HARC', f'-L{VUS_L}'))
                          for k, w in GRID]]
    dist = label_distribution(table, pool, measures)
    path = os.path.join(OUTPUT_DIR, f'label_distribution_{pool_name}_ndcg_kw.csv')
    dist.to_csv(path, index=False)
    print(f'label distribution of {pool_name} ({", ".join(pool)}) -> {os.path.relpath(path)}')


if __name__ == '__main__':
    main()
