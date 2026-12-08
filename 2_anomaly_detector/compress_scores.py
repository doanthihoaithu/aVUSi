"""Gzip the detector score files (S and DCM) in 2_anomaly_detector/results/<dataset>/ to save disk space.

Lossless: the .gz holds the same bytes as the CSV, and pandas / numpy read it directly, so the metrics computed
from it are identical. The readers (3_metric_calculator/recompute_metrics.py, runner_for_avg_ens.py) use
<file>.gz when <file> is absent, and fetch_scores_from_hpc.sh does not download a file again if its .gz exists.

Files compressed (everything else, e.g. results.csv, is left alone):
    <ds>/merged_results/<alg>/<s>.csv/anomaly-scores.csv
    <ds>/merged_results/<alg>/<s>.csv/docker-algorithm-dimension-contribution.csv
    <ds>/scores/<alg>/<s>.csv
    <ds>/scores/<alg>/<s>.csv.dimension_contribution

For each file: write <file>.gz.tmp, decompress it and compare the bytes with <file>, rename it to <file>.gz
(keeping the modification time), and only then delete <file>. An interrupted run is safe to repeat.

    python3 2_anomaly_detector/compress_scores.py asd                 # compress ASD
    python3 2_anomaly_detector/compress_scores.py asd --dry-run       # count files and bytes only
    python3 2_anomaly_detector/compress_scores.py smd settings_six --jobs 8
    python3 2_anomaly_detector/compress_scores.py asd --decompress    # undo: restore the plain CSVs

Uses only the Python standard library.
"""
import argparse
import gzip
import os
import shutil
import sys
import time
from multiprocessing import Pool

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
MERGED_NAMES = ('anomaly-scores.csv', 'docker-algorithm-dimension-contribution.csv')
CHUNK = 1 << 20


def score_files(ds_dir, compressed):
    """Plain (or, with compressed=True, .gz) S/DCM files of one dataset folder."""
    suffix = '.gz' if compressed else ''
    found = []
    merged = os.path.join(ds_dir, 'merged_results')
    scores = os.path.join(ds_dir, 'scores')
    if os.path.isdir(merged):
        for root, _, files in os.walk(merged):
            found += [os.path.join(root, f) for f in files if f in {n + suffix for n in MERGED_NAMES}]
    if os.path.isdir(scores):
        for root, _, files in os.walk(scores):
            found += [os.path.join(root, f) for f in files
                      if f.endswith('.csv' + suffix) or f.endswith('.csv.dimension_contribution' + suffix)]
    return sorted(found)


def same_bytes(plain, gz):
    with open(plain, 'rb') as a, gzip.open(gz, 'rb') as b:
        while True:
            x, y = a.read(CHUNK), b.read(CHUNK)
            if x != y:
                return False
            if not x:
                return True


def compress_one(task):
    path, level = task
    gz, tmp = path + '.gz', path + '.gz.tmp'
    size = os.path.getsize(path)
    if os.path.exists(gz):  # left over from an interrupted run: keep it only if it is complete
        if same_bytes(path, gz):
            os.remove(path)
            return path, size, os.path.getsize(gz), 'ok'
        os.remove(gz)
    with open(path, 'rb') as src, gzip.GzipFile(tmp, 'wb', compresslevel=level, mtime=0) as dst:
        shutil.copyfileobj(src, dst, CHUNK)
    if not same_bytes(path, tmp):
        os.remove(tmp)
        return path, size, 0, 'VERIFY FAILED'
    st = os.stat(path)
    os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
    os.replace(tmp, gz)
    os.remove(path)
    return path, size, os.path.getsize(gz), 'ok'


def decompress_one(task):
    gz, _ = task
    path, tmp = gz[:-3], gz[:-3] + '.tmp'
    with gzip.open(gz, 'rb') as src, open(tmp, 'wb') as dst:
        shutil.copyfileobj(src, dst, CHUNK)
    if not same_bytes(tmp, gz):
        os.remove(tmp)
        return gz, os.path.getsize(gz), 0, 'VERIFY FAILED'
    st = os.stat(gz)
    os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
    os.replace(tmp, path)
    os.remove(gz)
    return gz, os.path.getsize(path), os.path.getsize(path), 'ok'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('datasets', nargs='+', help='folders under 2_anomaly_detector/results, e.g. asd smd settings_six')
    p.add_argument('--level', type=int, default=6, help='gzip level 1-9 (default 6)')
    p.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--decompress', action='store_true', help='restore the plain files from the .gz')
    p.add_argument('--results-dir', default=RESULTS_DIR)
    args = p.parse_args(argv)

    failed = 0
    for ds in args.datasets:
        ds_dir = os.path.join(args.results_dir, ds)
        if not os.path.isdir(ds_dir):
            print(f'{ds}: no folder {ds_dir}', file=sys.stderr)
            failed += 1
            continue
        files = score_files(ds_dir, compressed=args.decompress)
        total = sum(os.path.getsize(f) for f in files)
        verb = 'decompress' if args.decompress else 'compress'
        print(f'{ds}: {len(files)} files to {verb}, {total / 1e9:.2f} GB')
        if args.dry_run or not files:
            continue
        work = decompress_one if args.decompress else compress_one
        t0, before, after, done = time.time(), 0, 0, 0
        with Pool(args.jobs) as pool:
            for path, b, a, status in pool.imap_unordered(work, [(f, args.level) for f in files], chunksize=4):
                done += 1
                if status != 'ok':
                    failed += 1
                    print(f'  {status}: {path}', file=sys.stderr)
                    continue
                before, after = before + b, after + a
                if done % 500 == 0:
                    print(f'  {done}/{len(files)}', flush=True)
        if args.decompress:
            print(f'{ds}: restored {after / 1e9:.2f} GB in {time.time() - t0:.0f} s')
        else:
            print(f'{ds}: {before / 1e9:.2f} GB -> {after / 1e9:.2f} GB '
                  f'({before / max(after, 1):.2f}x, saved {(before - after) / 1e9:.2f} GB) in {time.time() - t0:.0f} s')
    if failed:
        print(f'{failed} failures; the original files of the failed ones were kept', file=sys.stderr)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
