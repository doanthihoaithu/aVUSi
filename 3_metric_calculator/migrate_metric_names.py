"""
Rename stored measures to the names of metrics/names.py, in which every name carries all its parameters (2026-12-10):

    FFVUS_PR                                                            -> VUS_PR-L64
    INDEPENDENT_INTERPRETABILITY_NDCG_HIT_K_5_W_10_SCORE_WITH_SMOOTHING -> NDCG-k5-w10
    INTERPRETABILITY_CONDITIONAL_VOLUMN_PR_WITH_NDCG_HIT_K_5_W_10_M_50_SCORE_COMBINATION_WITH_SMOOTHING
                                                                        -> AVUSI-k5-w10-M50-L64
    ..._AUC_PR_WITH_NDCG_HIT_K_5_W_10_M_50_...                          -> AVUSI_AUCPR-k5-w10-M50
    (each also with its _computation_time column); L = vus_slope of the dataset in conf/config.yaml

    vus_pr_list.csv: n_interpretability_sensitivity_levels_<M>_M_list_M_<i>     -> <AVUSI name>_m_<i>
                     n_interpretability_sensitivity_levels_<M>_vus_pr_list_M_<i> -> <AVUSI name>_VUSi_<i>
        the old names had only M: the k and w of each curve are found from the data (the mean of the curve equals
        exactly one aVUSi column of the sibling results.csv); a curve without an exact match stops the migration
    metric_matrix.csv (reproduce_results/<ds>_data): <old name>/<alg> -> <new name>/<alg>, sum_acc_interp /
        mul_acc_interp -> ADDC- / HARC-k<k>-w<w>-L<L> (the dataset defaults; checked against the matrix)
    model selection (results/<ds>/model_selection, 4_model_selection/data/<ds>/{weights,train_subsets}): the short
        names VUS_PR, NDCG, AVUSI, NDCG1, AVUSI1, ADDC, HARC, ADDC1, HARC1 and the no-smoothing NDCG*_W0 / AVUSI*_W0,
        in the CSV text and in file / directory names (selectors <...>_<label>)

Removed (older metric versions whose parameters cannot be told; no code reads them): the SMD columns
INDEPENDENT_INTERPRETABILITY_NDCG_HIT_<k>_SCORE and INTERPRETABILITY_CONDITIONAL_VOLUMN_PR_WITH_NDCG_HIT_<k>_SCORE_COMBINATION
(+ run times), the vus_pr_L_* / vus_pr_M_* columns of vus_pr_list.csv, and results/smd/new_metrics/hbos/*_old.csv.

CSV rows are rewritten as text (csv module), so values are not re-formatted. Idempotent: already migrated files are
left as they are. Tracked files are renamed / removed with git.

    python 3_metric_calculator/migrate_metric_names.py            # dry run: what would change
    python 3_metric_calculator/migrate_metric_names.py --apply    # also on the cluster after git pull, for the
                                                                  # gitignored outputs (recomputed/, weights, ...)
"""
import argparse
import csv
import os
import re
import subprocess
import sys

import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(CURRENT_DIR)
sys.path.insert(0, CURRENT_DIR)
from metrics.names import TIME_SUFFIX, legacy_to_name, m_level_column, parse_name, vusi_column  # noqa: E402

csv.field_size_limit(sys.maxsize)
DATASETS = ['settings_six', 'smd', 'asd']
REMOVED_COLUMN = re.compile(r'^(INDEPENDENT_INTERPRETABILITY_NDCG_HIT_\d+_SCORE|'
                            r'INTERPRETABILITY_CONDITIONAL_VOLUMN_PR_WITH_NDCG_HIT_\d+_SCORE_COMBINATION)'
                            r'(_computation_time)?$|^vus_pr_[LM]_')
LEGACY_LOOKING = re.compile(r'FFVUS|INTERPRETABILITY|_HIT_|n_interpretability_sensitivity_levels_')
REMOVED_FILES = ['results/smd/new_metrics/hbos/results_old.csv', 'results/smd/new_metrics/hbos/vus_pr_list_old.csv']
# INDEPENDENT_INTERPRETABILITY_NDCG_HIT_<k>_SCORE_WITH_SMOOTHING (SMD RBF): a copy of the NDCG at some w of the same
# file (w = 30); dropped after checking that its values equal one ..._HIT_K_<k>_W_<w>_... column, value by value
DUPLICATE_NDCG = re.compile(r'^INDEPENDENT_INTERPRETABILITY_NDCG_HIT_(\d+)_SCORE_WITH_SMOOTHING(_computation_time)?$')
CURVE = re.compile(r'^n_interpretability_sensitivity_levels_(\d+)_(M_list|vus_pr_list)_M_(\d+)$')
# model selection short names -> full names (selector labels and measures)
MS_MAP = {'VUS_PR': 'VUS_PR-L64', 'NDCG': 'NDCG-k5-w10', 'AVUSI': 'AVUSI-k5-w10-M50-L64', 'NDCG1': 'NDCG-k1-w10',
          'AVUSI1': 'AVUSI-k1-w10-M50-L64', 'ADDC': 'ADDC-k5-w10-L64', 'HARC': 'HARC-k5-w10-L64',
          'ADDC1': 'ADDC-k1-w10-L64', 'HARC1': 'HARC-k1-w10-L64',
          'NDCG_W0': 'NDCG-k5-w0', 'NDCG5_W0': 'NDCG-k5-w0', 'AVUSI_W0': 'AVUSI-k5-w0-M50-L64',
          'AVUSI5_W0': 'AVUSI-k5-w0-M50-L64', 'NDCG1_W0': 'NDCG-k1-w0', 'AVUSI1_W0': 'AVUSI-k1-w0-M50-L64'}
# a short name as a whole token: not inside a longer word, and not already followed by its parameters ('-')
MS_TOKEN = re.compile(r'(?<![A-Za-z0-9])(' + '|'.join(sorted(MS_MAP, key=len, reverse=True)) + r')(?![A-Za-z0-9-])')


def ms_sub(text):
    return MS_TOKEN.sub(lambda m: MS_MAP[m.group(1)], text)


class Migration:
    def __init__(self, apply):
        self.apply = apply
        self.tracked = set(subprocess.run(['git', 'ls-files'], cwd=REPO_DIR, capture_output=True,
                                          text=True).stdout.split())
        self.n_files = self.n_moves = self.n_removed = 0

    def rel(self, path):
        return os.path.relpath(path, REPO_DIR)

    # ── CSV text ──────────────────────────────────────────────────────────────────────────────────────────
    def read(self, path):
        with open(path, newline='') as f:
            return list(csv.reader(f))

    def write(self, path, rows, what):
        self.n_files += 1
        print(f'{"rewrite" if self.apply else "would rewrite"} {self.rel(path)}: {what}')
        if self.apply:
            with open(path + '.tmp', 'w', newline='') as f:
                csv.writer(f, lineterminator='\n').writerows(rows)
            os.replace(path + '.tmp', path)

    def rename_columns(self, path, new_header, rows, what):
        """new_header: one new name per column, None to drop the column."""
        keep = [i for i, c in enumerate(new_header) if c is not None]
        out = [[new_header[i] for i in keep]] + [[r[i] if i < len(r) else '' for i in keep] for r in rows[1:]]
        assert len(set(out[0])) == len(out[0]), f'{path}: duplicate columns after renaming'
        self.write(path, out, what)

    def results_csv(self, path, L):
        """results.csv-like file: legacy measure columns renamed, removed columns dropped."""
        rows = self.read(path)
        if not rows:
            return
        header = rows[0]
        new = []
        for j, c in enumerate(header):
            dup = DUPLICATE_NDCG.match(c)
            if dup and dup.group(2):  # run time of a duplicate: dropped with it
                new.append(None)
            elif dup:
                values = [r[j] for r in rows[1:]]
                same = [h for i, h in enumerate(header) if re.fullmatch(
                    rf'INDEPENDENT_INTERPRETABILITY_NDCG_HIT_K_{dup.group(1)}_W_\d+_SCORE_WITH_SMOOTHING', h)
                    and [r[i] for r in rows[1:]] == values]
                assert same, f'{path}: {c} equals no NDCG column of the file'
                new.append(None)
            elif REMOVED_COLUMN.match(c):
                new.append(None)
            else:
                name = legacy_to_name(c, L)
                assert name or not LEGACY_LOOKING.search(c), f'{path}: unknown legacy column {c}'
                new.append(name or c)
        if new != header:
            n_drop = sum(c is None for c in new)
            n_ren = sum(1 for a, b in zip(header, new) if b is not None and a != b)
            self.rename_columns(path, new, rows, f'{n_ren} columns renamed, {n_drop} dropped')

    def curve_csv(self, path, L):
        """vus_pr_list.csv: each curve named after its aVUSi (k, w found from the sibling results.csv)."""
        rows = self.read(path)
        header = rows[0]
        if not any(CURVE.match(c) or REMOVED_COLUMN.match(c) for c in header):
            return
        results_path = os.path.join(os.path.dirname(path), 'results.csv')
        res = self.read(results_path)
        res_header = [legacy_to_name(c, L) or c for c in res[0]]
        res_index = {r[0]: r for r in res[1:]}
        curve_rows = {r[0]: r for r in rows[1:]}
        series = [s for s in curve_rows if s in res_index]
        avusi_cols = {}  # M -> [(k, w, column index in results)]
        for j, c in enumerate(res_header):
            parsed = parse_name(c)
            if parsed and parsed[0] == 'AVUSI':
                avusi_cols.setdefault(parsed[1]['M'], []).append((parsed[1]['k'], parsed[1]['w'], j))
        name_of = {}  # M -> aVUSi name of the stored curve
        for M in sorted({int(m.group(1)) for c in header if (m := CURVE.match(c))}):
            idx = [header.index(f'n_interpretability_sensitivity_levels_{M}_vus_pr_list_M_{i}') for i in range(M)]
            matches = []
            for k, w, j in avusi_cols.get(M, []):
                diffs = []
                for s in series:
                    vals, ref = [curve_rows[s][i] for i in idx], res_index[s][j]
                    if '' in vals or ref == '':
                        continue
                    diffs.append(abs(np.mean([float(v) for v in vals]) - float(ref)))
                if diffs and max(diffs) < 1e-9:
                    matches.append((k, w, len(diffs)))
            assert len(matches) == 1, f'{path}: curve M={M} matches {matches} (need exactly one aVUSi column)'
            k, w, n = matches[0]
            name_of[M] = f'AVUSI-k{k}-w{w}-M{M}-L{L}'
            print(f'   {self.rel(path)}: curve M={M} is aVUSi k={k} w={w} (exact on {n} series)')
        new = []
        for c in header:
            m = CURVE.match(c)
            if REMOVED_COLUMN.match(c):
                new.append(None)
            elif m:
                M, kind, i = int(m.group(1)), m.group(2), int(m.group(3))
                new.append((m_level_column if kind == 'M_list' else vusi_column)(name_of[M], i))
            else:
                new.append(c)
        self.rename_columns(path, new, rows, f'curves named {sorted(name_of.values())}')

    def metric_matrix(self, path, cfg):
        """reproduce_results/<ds>_data/metric_matrix.csv: '<measure>/<alg>' columns."""
        L, k, w = cfg['vus_slope'], cfg['default_selected_k'], cfg['default_selected_smoothing_window']
        rows = self.read(path)
        header = rows[0]
        new = []
        for c in header:
            measure, sep, alg = c.partition('/')
            if not sep:
                new.append(c)
                continue
            name = {'sum_acc_interp': f'ADDC-k{k}-w{w}-L{L}', 'mul_acc_interp': f'HARC-k{k}-w{w}-L{L}'}.get(measure)
            name = name or legacy_to_name(measure, L) or measure
            assert not LEGACY_LOOKING.search(name), f'{path}: unknown legacy column {c}'
            new.append(f'{name}/{alg}')
        if new == header:
            return
        # check the AddC columns: (VUS-PR + NDCG@k) / 2 of the same matrix, so k and w are those of the defaults
        col = {c: i for i, c in enumerate(new)}
        for c in new:
            if c.startswith('ADDC-'):
                alg = c.split('/', 1)[1]
                a, b = col.get(f'VUS_PR-L{L}/{alg}'), col.get(f'NDCG-k{k}-w{w}/{alg}')
                assert a is not None and b is not None, f'{path}: no VUS-PR / NDCG column for {c}'
                worst = max((abs((float(r[a]) + float(r[b])) / 2 - float(r[col[c]])) for r in rows[1:]
                             if r[a] and r[b] and r[col[c]]), default=0.0)
                assert worst < 1e-9, f'{path}: {c} is not (VUS-PR + NDCG-k{k}-w{w}) / 2 ({worst})'
        self.rename_columns(path, new, rows, 'measure columns renamed')

    def ms_text(self, path):
        with open(path) as f:
            text = f.read()
        new = ms_sub(text)
        if new != text:
            assert not re.search(r'INTERPRETABILITY|HIT_K', text), f'{path}: long names in a model-selection file'
            self.n_files += 1
            print(f'{"rewrite" if self.apply else "would rewrite"} {self.rel(path)}: short label names')
            if self.apply:
                with open(path + '.tmp', 'w') as f:
                    f.write(new)
                os.replace(path + '.tmp', path)

    # ── files ─────────────────────────────────────────────────────────────────────────────────────────────
    def git_tracked(self, path):
        rel = self.rel(path)
        return rel in self.tracked or any(t.startswith(rel + '/') for t in self.tracked)

    def move(self, src, dst):
        assert not os.path.exists(dst), dst
        self.n_moves += 1
        if self.n_moves <= 20 or not self.apply:
            print(f'{"mv" if self.apply else "would mv"} {self.rel(src)} -> {os.path.basename(dst)}')
        if self.apply:
            if self.git_tracked(src):
                subprocess.run(['git', 'mv', src, dst], cwd=REPO_DIR, check=True)
            else:
                os.rename(src, dst)

    def remove(self, path):
        if not os.path.exists(path):
            return
        self.n_removed += 1
        print(f'{"rm" if self.apply else "would rm"} {self.rel(path)}')
        if self.apply:
            if self.git_tracked(path):
                subprocess.run(['git', 'rm', '-q', path], cwd=REPO_DIR, check=True)
            else:
                os.remove(path)

    def ms_names(self, root):
        for dp, ds, fs in sorted(os.walk(root), key=lambda t: -t[0].count(os.sep)):  # deepest first
            for name in fs + ds:
                new = ms_sub(name)
                if new != name:
                    self.move(os.path.join(dp, name), os.path.join(dp, new))


def load_cfg():
    from omegaconf import OmegaConf
    path = os.path.join(REPO_DIR, 'conf', 'config.yaml')
    return OmegaConf.load(path if os.path.exists(path) else path + '.example').parameter_sensitivity_analysis.datasets


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--apply', action='store_true', help='do it (default: dry run)')
    args = p.parse_args(argv)
    mig = Migration(args.apply)
    cfgs = load_cfg()
    for rel in REMOVED_FILES:
        mig.remove(os.path.join(REPO_DIR, rel))
    for ds in DATASETS:
        if ds not in cfgs:
            continue
        L = cfgs[ds]['vus_slope']
        roots = [os.path.join(REPO_DIR, 'results', ds), os.path.join(REPO_DIR, '2_anomaly_detector', 'results', ds)]
        for root in roots:
            for dp, dirs, fs in os.walk(root):
                # merged_results/: per-run outputs of the detector runner, scored by an older metric code
                # (INTERPRETABILITY_HIT_<k>_SCORE, ...): left as they are, like the scores themselves
                dirs[:] = [d for d in dirs if d not in ('model_selection', 'merged_results', 'scores', 'data')]
                for f in sorted(fs):
                    path = os.path.join(dp, f)
                    if mig.rel(path) in REMOVED_FILES:
                        continue
                    if f.startswith('vus_pr_list') and f.endswith('.csv'):
                        mig.curve_csv(path, L)
                    elif f.endswith('.csv') and (f == 'results.csv' or 'recomputed' in dp.split(os.sep)):
                        mig.results_csv(path, L)
        matrix = os.path.join(REPO_DIR, 'reproduce_results', f'{ds}_data', 'metric_matrix.csv')
        if os.path.exists(matrix):
            mig.metric_matrix(matrix, cfgs[ds])
        ms_root = os.path.join(REPO_DIR, 'results', ds, 'model_selection')
        for dp, _, fs in os.walk(ms_root):
            for f in fs:
                if f.endswith('.csv'):
                    mig.ms_text(os.path.join(dp, f))
        for root in [ms_root, *(os.path.join(REPO_DIR, '4_model_selection', 'data', ds, d)
                                for d in ('weights', 'train_subsets'))]:
            if os.path.isdir(root):
                mig.ms_names(root)
    print(f'{"done" if args.apply else "dry run"}: {mig.n_files} files rewritten, {mig.n_moves} renamed, '
          f'{mig.n_removed} removed')


if __name__ == '__main__':
    main()
