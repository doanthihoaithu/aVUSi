"""
Recompute VUS-PR, NDCG@k and aVUSi from the detector scores (S, DCM) and the labels (L, DL), for any dataset
(settings_six, smd, asd), and write them in the column format of results/<dataset>/results.csv so the two can be
compared with compare_recomputed_results.py. Column names: metrics/names.py (VUS_PR-L<L>, NDCG-k<k>-w<w>,
AVUSI-k<k>-w<w>-M<M>-L<L>, each with a <name>_computation_time column).

    python 3_metric_calculator/recompute_metrics.py --dataset asd                    # default k, w, M only
    python 3_metric_calculator/recompute_metrics.py --dataset smd --grid reference   # every (k, w, M) in results/
    python 3_metric_calculator/recompute_metrics.py --dataset settings_six --n-jobs 8 --series all
    python 3_metric_calculator/recompute_metrics.py --dataset settings_six --series non-paper --gpu

Inputs (gitignored, fetched with 2_anomaly_detector/fetch_scores_from_hpc.sh and fetch_data_from_hpc.sh):
    labels  <data_folder>/semisupervised/<s>.csv (+ .labels.csv)            Synthetic: one folder for all series
            <data_folder>/<s>/semisupervised/<s>.csv (+ .labels.csv)        SMD, ASD: one folder per series
    scores  <results>/<ds>/merged_results/<alg>/<s>.csv/anomaly-scores.csv (+ docker-algorithm-dimension-contribution.csv)
            <results>/<ds>/scores/<alg>/<s>.csv (+ <s>.csv.dimension_contribution)   AvgEns on SMD/ASD
            each may also be gzip-compressed (<file>.gz, see 2_anomaly_detector/compress_scores.py)
Output:
    <results>/<ds>/recomputed/<grid>/<alg>/<s>.csv   one row per (algorithm, series); existing files are skipped,
                                                     so an interrupted run resumes where it stopped
    <results>/<ds>/recomputed/<grid>/results.csv     all rows merged, same columns as results/<ds>/results.csv
    with --series non-paper the same files go to <results>/<ds>/recomputed/<grid>-non-paper/ instead, so the
    paper-set folder (compared with results/) keeps only the paper series

Grids:
    default    the defaults in conf/config.yaml (parameter_sensitivity_analysis.datasets.<ds>.default_selected_*),
               i.e. the values behind the ranking and Kendall-tau figures
    reference  every (k, w) and (k, w, M) that has a column in results/<ds>/results.csv (one-at-a-time sweeps
               around the defaults, Figs. 8 and 9)
    ndcg1      NDCG@1 at the default w only (no aVUSi), e.g. as a selector label in 4_model_selection
    k1         NDCG@1 and aVUSi@1 at the default w and M (4_model_selection measures NDCG-k1-w10 / AVUSI-k1-w10-M50-L64)

The metric code in metrics/ is used unchanged; computation times are machine-dependent and not compared.
"""
import argparse
import contextlib
import io
import os
import sys
import time
from multiprocessing import Pool

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(CURRENT_DIR)

sys.path.insert(0, CURRENT_DIR)
from metrics.names import TIME_SUFFIX, avusi_name, ndcg_name, parse_name, vus_pr_name  # noqa: E402


def reference_path(dataset):
    return os.path.join(REPO_DIR, 'results', dataset, 'results.csv')


def grid_from_columns(columns):
    """(k, w) pairs and (k, w, M) triples that have a column in a results.csv header (names of metrics/names.py)."""
    parsed = [p for c in columns if (p := parse_name(c))]
    ndcg = sorted({(p['k'], p['w']) for kind, p in parsed if kind == 'NDCG'})
    avusi = sorted({(p['k'], p['w'], p['M']) for kind, p in parsed if kind == 'AVUSI'})
    return ndcg, avusi


def default_grid(cfg):
    k, w = cfg.default_selected_k, cfg.default_selected_smoothing_window
    m = cfg.default_selected_n_interpretability_sensitivity_levels
    return [(k, w)], [(k, w, m)]


def series_files(data_folder, series):
    """X (with L as last column) and DL paths of one series, for both data layouts."""
    for base in (os.path.join(data_folder, 'semisupervised', series),
                 os.path.join(data_folder, series, 'semisupervised', series)):
        if os.path.exists(base + '.csv'):
            return base + '.csv', base + '.labels.csv'
    return None


def _plain_or_gz(path):
    """path, or path + '.gz' if only the compressed copy exists (compress_scores.py); pandas reads both."""
    return path if os.path.exists(path) or not os.path.exists(path + '.gz') else path + '.gz'


def score_files(results_dir, algorithm, series):
    """S and DCM paths of one (algorithm, series), for both score layouts, plain or gzip-compressed."""
    merged = os.path.join(results_dir, 'merged_results', algorithm, series + '.csv')
    candidates = [
        (os.path.join(merged, 'anomaly-scores.csv'), os.path.join(merged, 'docker-algorithm-dimension-contribution.csv')),
        (os.path.join(results_dir, 'scores', algorithm, series + '.csv'),
         os.path.join(results_dir, 'scores', algorithm, series + '.csv.dimension_contribution')),
    ]
    for s_path, dcm_path in candidates:
        s_path, dcm_path = _plain_or_gz(s_path), _plain_or_gz(dcm_path)
        if os.path.exists(s_path) and os.path.exists(dcm_path):
            return s_path, dcm_path
    return None


def all_series(data_folder):
    """Every series with labels in the data folder (both layouts)."""
    names = set()
    flat = os.path.join(data_folder, 'semisupervised')
    if os.path.isdir(flat):
        names |= {f[:-len('.labels.csv')] for f in os.listdir(flat) if f.endswith('.labels.csv')}
    for d in os.listdir(data_folder) if os.path.isdir(data_folder) else []:
        if os.path.exists(os.path.join(data_folder, d, 'semisupervised', d + '.labels.csv')):
            names.add(d)
    return sorted(names)


# ── worker ───────────────────────────────────────────────────────────────────
_STATE = {}


def _init_worker(metric_cfg, ndcg_grid, avusi_grid, use_gpu, vus_pr=True):
    if not use_gpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0, CURRENT_DIR)
    import torch
    torch.set_num_threads(1)
    _STATE.update(cfg=metric_cfg, ndcg_grid=ndcg_grid, avusi_grid=avusi_grid, vus_pr=vus_pr)


def _metric_kwargs(cfg, k, w, m=None):
    """Metric arguments that make IndependentNDCG / AVUSI compute exactly one (k, w[, M]) combination."""
    kw = dict(max_k=k, max_smoothing_window=w, k_slide=1, smoothing_window_slide=1, fix_k=True,
              fix_smoothing_window=True, default_selected_k=k, default_selected_smoothing_window=w)
    if m is not None:
        kw.update(max_n_interpretability_sensitivity_levels=m, n_interpretability_sensitivity_levels_slide=1,
                  fix_n_interpretability_sensitivity_levels=True,
                  default_selected_n_interpretability_sensitivity_levels=m,
                  vus_slope=cfg['vus_slope'], vus_n_thresholds=cfg['vus_n_thresholds'])
    return kw


def compute_one(task):
    """All metrics of one (algorithm, series); writes one CSV row. Returns (task, status)."""
    import numpy as np
    import pandas as pd
    from metrics.ffvus.ffvus_metrics import FFVUS
    from metrics.interpretability_metrics import AVUSI, IndependentNDCG

    algorithm, series, x_path, dl_path, s_path, dcm_path, out_path = task
    cfg = _STATE['cfg']
    L = pd.read_csv(x_path).iloc[:, -1].values
    DL = pd.read_csv(dl_path, index_col=0).values
    S = pd.read_csv(s_path, header=None).values.reshape(-1)
    DCM = pd.read_csv(dcm_path, header=None).values
    if not (len(L) == len(DL) == len(S) == len(DCM)):
        return task, f'length mismatch L {len(L)} DL {len(DL)} S {len(S)} DCM {len(DCM)}'

    row = {'test_batch_id': series + '.out', 'algorithm': algorithm}
    t0 = time.time()
    if _STATE.get('vus_pr', True):
        res = FFVUS(slope=cfg['vus_slope']).score(L, S)
        col = vus_pr_name(cfg['vus_slope'])
        row[col], row[col + TIME_SUFFIX] = res['value'], res['computation_time']
    for k, w in _STATE['ndcg_grid']:
        res = IndependentNDCG(**_metric_kwargs(cfg, k, w)).score_for_different_k(S, DL, DCM)[(k, w)]
        col = ndcg_name(k, w)
        row[col], row[col + TIME_SUFFIX] = res['value'], res['computation_time']
    for k, w, m in _STATE['avusi_grid']:
        with contextlib.redirect_stdout(io.StringIO()):  # AVUSI prints one line per combination
            res = AVUSI(**_metric_kwargs(cfg, k, w, m)).score_for_different_k(L, S, DL, DCM)[(k, w, m)]
        col = avusi_name(k, w, m, cfg['vus_slope'])
        row[col], row[col + TIME_SUFFIX] = res['value'], res['computation_time']

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + '.tmp'
    pd.DataFrame([row]).to_csv(tmp, index=False)
    os.replace(tmp, out_path)  # a row file exists only when complete
    return task, f'ok {time.time() - t0:.1f}s'


# ── main ─────────────────────────────────────────────────────────────────────
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', required=True, help='settings_six, smd, asd or shad (a key of datasets in the config)')
    p.add_argument('--grid', choices=['default', 'reference', 'ndcg1', 'k1', 'k2', 'w0', 'k2w0', 'ndcg-kw', 'avusi-kw'],
                   default='default',
                   help='w0: NDCG@k and aVUSi@k for k = 5 and 1 without DCM smoothing (w = 0; M of the config); '
                        'k2w0: the same for k = 2; k1 / k2: NDCG@k and aVUSi@k for k = 1 / 2 at the w and M of the config; '
                        'ndcg-kw: NDCG@k only (no aVUSi) for k = 1..5 and w = 0, 2, 4, 6, 8, 10; '
                        'avusi-kw: aVUSi@k only (no NDCG) for the same (k, w) grid at the M of the config')
    p.add_argument('--skip-columns-of', nargs='+', default=[], metavar='CSV',
                   help='leave out of the grid every NDCG / aVUSi combination that already has a column in one of '
                        'these results.csv files (each must hold it for every row of the run)')
    p.add_argument('--no-vus-pr', action='store_true',
                   help='leave VUS-PR out of the rows (it does not depend on k, w and is already stored elsewhere)')
    p.add_argument('--series', choices=['paper', 'all', 'non-paper'], default='paper',
                   help='paper: the series in results/<ds>/results.csv; all: every series with labels; '
                        'non-paper: every series with labels that is not in results/<ds>/results.csv '
                        '(written to recomputed/<grid>-non-paper/)')
    p.add_argument('--algorithms', nargs='+',
                   help='default: the algorithms in results/<ds>/results.csv; with --series non-paper only those '
                        'that have scores for at least one of these series (Synthetic: no AvgEns)')
    p.add_argument('--n-jobs', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument('--gpu', action='store_true',
                   help='let FFVUS/AVUSI use CUDA (default: CPU, as in the tests). Forces --n-jobs 1: on 2026-12-08, '
                        '12 workers sharing one GPU gave wrong VUS-PR/aVUSi for ~13%% of the Synthetic rows (up to '
                        '0.08 off), while one GPU process and the CPU reproduced results/ exactly')
    p.add_argument('--parallel-gpu', action='store_true',
                   help='with --gpu, keep --n-jobs workers on the GPU (faster, but some VUS-PR/aVUSi values come out '
                        'slightly wrong, see --gpu)')
    p.add_argument('--config', default=os.path.join(REPO_DIR, 'conf', 'config.yaml'))
    p.add_argument('--limit', type=int, help='only the first N series (smoke test)')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.gpu and args.n_jobs != 1 and not args.parallel_gpu:
        print(f'--gpu: using --n-jobs 1 instead of {args.n_jobs} (several workers on one GPU gave wrong values)')
        args.n_jobs = 1
    import pandas as pd
    from omegaconf import OmegaConf

    config_path = args.config if os.path.exists(args.config) else args.config + '.example'
    config = OmegaConf.load(config_path)
    config.mts_running_dataset = args.dataset
    data_folder = os.path.join(REPO_DIR, config.data_folder)
    results_dir = os.path.dirname(os.path.join(REPO_DIR, config.merge_results.results_path))
    cfg = config.parameter_sensitivity_analysis.datasets[args.dataset]
    metric_cfg = {'vus_slope': cfg.vus_slope, 'vus_n_thresholds': cfg.vus_n_thresholds}

    if os.path.exists(reference_path(args.dataset)):
        reference = pd.read_csv(reference_path(args.dataset))
    else:  # a dataset without paper results yet (e.g. shad): use --series all and --algorithms
        assert args.series == 'all' and args.algorithms and args.grid != 'reference', \
            f'{reference_path(args.dataset)} does not exist: pass --series all and --algorithms'
        reference = pd.DataFrame(columns=['algorithm', 'test_batch_id'])
    if args.grid in ('w0', 'k2w0'):
        ks = (5, 1) if args.grid == 'w0' else (2,)
        ndcg_grid = [(k, 0) for k in ks]
        avusi_grid = [(k, 0, cfg.default_selected_n_interpretability_sensitivity_levels) for k in ks]
    elif args.grid == 'ndcg-kw':
        ndcg_grid = [(k, w) for k in range(1, 6) for w in range(0, 11, 2)]
        avusi_grid = []
    elif args.grid == 'avusi-kw':
        ndcg_grid = []
        avusi_grid = [(k, w, cfg.default_selected_n_interpretability_sensitivity_levels)
                      for k in range(1, 6) for w in range(0, 11, 2)]
    elif args.grid in ('ndcg1', 'k1', 'k2'):
        w, k = cfg.default_selected_smoothing_window, 2 if args.grid == 'k2' else 1
        ndcg_grid = [(k, w)]
        avusi_grid = [(k, w, cfg.default_selected_n_interpretability_sensitivity_levels)] if args.grid != 'ndcg1' else []
    else:
        ndcg_grid, avusi_grid = (default_grid(cfg) if args.grid == 'default'
                                 else grid_from_columns(reference.columns))
    for path in args.skip_columns_of:  # combinations already computed elsewhere
        have_ndcg, have_avusi = grid_from_columns(pd.read_csv(path, nrows=0).columns)
        ndcg_grid = [c for c in ndcg_grid if c not in have_ndcg]
        avusi_grid = [c for c in avusi_grid if c not in have_avusi]
    algorithms = args.algorithms or sorted(reference['algorithm'].unique())
    paper_series = sorted(s[:-len('.out')] for s in reference['test_batch_id'].unique())
    if args.series == 'paper':
        series = paper_series
    elif args.series == 'all':
        series = all_series(data_folder)
    else:
        series = sorted(set(all_series(data_folder)) - set(paper_series))
        if not args.algorithms:  # skip algorithms never run on these series (AvgEns exists for the paper set only)
            algorithms = [a for a in algorithms if any(score_files(results_dir, a, s) for s in series)]
    if args.limit:
        series = series[:args.limit]
    out_dir = os.path.join(results_dir, 'recomputed',
                           args.grid + ('-non-paper' if args.series == 'non-paper' else ''))

    print(f'Config: {os.path.relpath(config_path, REPO_DIR)} | dataset {args.dataset} | grid {args.grid}: '
          f'{len(ndcg_grid)} NDCG, {len(avusi_grid)} aVUSi combinations')
    print(f'{len(algorithms)} algorithms x {len(series)} series -> {os.path.relpath(out_dir, REPO_DIR)}')

    tasks, skipped, missing = [], 0, []
    for s in series:
        labels = series_files(data_folder, s)
        for alg in algorithms:
            out_path = os.path.join(out_dir, alg, s + '.csv')
            if os.path.exists(out_path):
                skipped += 1
                continue
            scores = score_files(results_dir, alg, s)
            if labels is None or scores is None:
                missing.append(f'{alg}/{s}: no {"labels" if labels is None else "scores"}')
                continue
            tasks.append((alg, s, *labels, *scores, out_path))
    print(f'{len(tasks)} to compute, {skipped} already done, {len(missing)} without inputs')
    for m in missing[:10]:
        print('  missing', m)

    failed = []
    if tasks:
        with Pool(args.n_jobs, initializer=_init_worker,
                  initargs=(metric_cfg, ndcg_grid, avusi_grid, args.gpu, not args.no_vus_pr)) as pool:
            for i, (task, status) in enumerate(pool.imap_unordered(compute_one, tasks), 1):
                if not status.startswith('ok'):
                    failed.append((task[0], task[1], status))
                print(f'[{i}/{len(tasks)}] {task[0]} {task[1]}: {status}', flush=True)

    # Merge every row file in out_dir, not only this run's selection, so a run with --algorithms or --limit
    # does not shrink results.csv.
    rows = [pd.read_csv(os.path.join(out_dir, alg, f))
            for alg in sorted(os.listdir(out_dir)) if os.path.isdir(os.path.join(out_dir, alg))
            for f in sorted(os.listdir(os.path.join(out_dir, alg))) if f.endswith('.csv')]
    if rows:
        merged = pd.concat(rows, ignore_index=True)
        merged['dataset'] = args.dataset
        merged.to_csv(os.path.join(out_dir, 'results.csv'), index=False)
        print(f'Merged {len(merged)} rows into {os.path.relpath(os.path.join(out_dir, "results.csv"), REPO_DIR)}')
    for f in failed:
        print('FAILED', *f)
    return 1 if failed or missing else 0


if __name__ == '__main__':
    sys.exit(main())
