"""
Compare recomputed measures with the reference results/<dataset>/results.csv (the input of the paper figures).

    python 3_metric_calculator/compare_recomputed_results.py --dataset asd               # grid "default"
    python 3_metric_calculator/compare_recomputed_results.py --dataset smd --grid reference
    python 3_metric_calculator/compare_recomputed_results.py --dataset asd --recomputed path/to/results.csv

Rows are matched on (algorithm, test_batch_id); only metric columns present in both files are compared
(*_computation_time is machine-dependent and skipped). Reported per column: max |diff| and the number of rows above
the tolerance. Reference rows or columns missing from the recomputation are listed. A value that is empty (NaN) in the
reference but recomputed is only reported (e.g. the SMD scenarios, whose reference rows have only the older
unsmoothed NDCG columns). Exit status 1 if any value differs by more than --tol, if the recomputation is NaN where
the reference has a value, or if nothing could be compared.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(CURRENT_DIR)
KEY = ['algorithm', 'test_batch_id']


def compare(recomputed: pd.DataFrame, reference: pd.DataFrame, tol: float):
    """Return (rows of a per-column report, summary dict)."""
    ref_metrics = [c for c in reference.columns
                   if c not in KEY + ['dataset'] and not c.endswith('_computation_time')
                   and not c.startswith('Unnamed') and pd.api.types.is_numeric_dtype(reference[c])]
    common = [c for c in ref_metrics if c in recomputed.columns]
    merged = recomputed.merge(reference, on=KEY, how='inner', suffixes=('_new', '_ref'))
    report = []
    for c in common:
        new, ref = merged[c + '_new'], merged[c + '_ref']
        diff = (new - ref).abs()
        report.append({'column': c, 'max_abs_diff': float(diff.max()) if diff.notna().any() else np.nan,
                       'rows_above_tol': int((diff > tol).sum()),
                       'nan_mismatch': int((new.isna() & ref.notna()).sum()),   # lost a reference value
                       'reference_empty': int((ref.isna() & new.notna()).sum())})  # reference has no value
    ref_keys = set(map(tuple, reference[KEY].values))
    new_keys = set(map(tuple, recomputed[KEY].values))
    summary = {
        'matched_rows': len(merged),
        'reference_rows_not_recomputed': len(ref_keys - new_keys),
        'recomputed_rows_not_in_reference': len(new_keys - ref_keys),
        'compared_columns': len(common),
        'reference_columns_not_recomputed': [c for c in ref_metrics if c not in recomputed.columns],
    }
    return report, summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', required=True)
    p.add_argument('--grid', default='default', help='sub-folder of recomputed/ written by recompute_metrics.py')
    p.add_argument('--recomputed', help='path of the recomputed results.csv (overrides --grid)')
    p.add_argument('--reference', help='default: results/<dataset>/results.csv')
    p.add_argument('--tol', type=float, default=1e-6)
    args = p.parse_args(argv)

    recomputed_path = args.recomputed or os.path.join(REPO_DIR, '2_anomaly_detector', 'results', args.dataset,
                                                      'recomputed', args.grid, 'results.csv')
    reference_path = args.reference or os.path.join(REPO_DIR, 'results', args.dataset, 'results.csv')
    recomputed, reference = pd.read_csv(recomputed_path), pd.read_csv(reference_path)
    report, summary = compare(recomputed, reference, args.tol)

    print(f'recomputed: {os.path.relpath(recomputed_path, REPO_DIR)} ({len(recomputed)} rows)')
    print(f'reference:  {os.path.relpath(reference_path, REPO_DIR)} ({len(reference)} rows)')
    print(f"matched rows {summary['matched_rows']} | reference rows not recomputed "
          f"{summary['reference_rows_not_recomputed']} | recomputed rows not in reference "
          f"{summary['recomputed_rows_not_in_reference']}")
    print(f"compared metric columns {summary['compared_columns']} | reference metric columns not recomputed "
          f"{len(summary['reference_columns_not_recomputed'])}")
    for c in summary['reference_columns_not_recomputed'][:8]:
        print('   not recomputed:', c)
    if len(summary['reference_columns_not_recomputed']) > 8:
        print(f"   ... and {len(summary['reference_columns_not_recomputed']) - 8} more")

    bad = [r for r in report if r['rows_above_tol'] or r['nan_mismatch']]
    worst = sorted(report, key=lambda r: -np.nan_to_num(r['max_abs_diff']))
    empty = {r['column']: r['reference_empty'] for r in report if r['reference_empty']}
    if empty:
        print(f'reference empty but recomputed: {sum(empty.values())} values in {len(empty)} columns (not an error)')
    print(f'\nlargest differences (tol {args.tol:g}):')
    for r in worst[:10]:
        print(f"  {r['max_abs_diff']:.3e}  rows>tol {r['rows_above_tol']:5d}  nan-mismatch {r['nan_mismatch']}  {r['column']}")
    ok = not bad and summary['matched_rows'] > 0 and summary['compared_columns'] > 0
    print('\nRESULT:', 'MATCH' if ok else f'DIFFERENT ({len(bad)} columns)' if bad else 'NOTHING COMPARED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
