# AGENTS.md

Guidance for AI coding agents working in this repository.

## Project

**aVUSi** — an evaluation metric for Multivariate Time Series Anomaly Detection (MTS-AD) that joins
detection accuracy (VUS-PR) and interpretability (NDCG@k over dimension contributions) into one score.
This is a research-code repo accompanying a paper; `README.md` is the user-facing doc and
`reproducible_notes` is the step-by-step reproduction guide. Read both before non-trivial changes.

What the code does, end to end:
1. Generate synthetic MTS with dimension-wise anomaly labels (external synthsensor fork) and convert them into
   detector-ready batches; real datasets (SMD, ASD) provide dimension-wise labels natively.
2. Run 10 interpretable detectors (HBOS, CBLOF, COPOD, RBF, AE, DAE, EncDec-AD, TranAD, OmniAnomaly, MTAD-GAT)
   plus the AvgEns ensemble; each outputs an anomaly score `S` and a dimension contribution matrix `DCM`.
3. Score every detector/series with VUS-PR (accuracy), IndepNDCG (interpretability) and aVUSi (joint), including
   hyperparameter sweeps over `k`, `w`, `M` and timing measurements.
4. Plot paper figures from the pre-computed CSVs in `results/`.

The target manuscript is `aVUSi_overleaf/main_ECML_PKDD.tex` (ECML PKDD / DAMI), which reports results on
**three** datasets: Synthetic (`settings_six`), SMD and ASD. The repo currently only contains results and plotting
support for Synthetic and SMD; ASD data and several figure scripts (Kendall τ heatmap, synthetic scenarios,
DCM heatmap, "only aVUSi" k/M variants) are still missing.

## Environments

The project runs in two places. Keep code path-agnostic (resolve paths from `get_project_root()` / config,
never hard-code `/home/thudth/...` or `~/projects/...`) so the same commit works on both.

| | Local workstation | LNGS HPC cluster |
|---|---|---|
| Host | this machine (Linux) | `doan@login.hpc.lngs.infn.it` (login node) |
| Project path | `/home/thudth/PycharmProjects/aVUSi` | `~/projects/aVUSi` |
| Python env | conda `tf_gpu` (Python 3.12, torch 2.6+cu124, TF, numpy 1.26, pytest) | to be confirmed |
| Typical use | development, tests, metric demo, plotting figures | heavy runs: detector training/inference (Module 2), metric recomputation over all batches (Module 3) |

- Sync code between the two via git (`origin` = `github.com:doanthihoaithu/aVUSi`): commit/push locally, `git pull`
  on the cluster. Don't edit code directly on the cluster without committing it back.
- Generated data and results (`*/data`, `*/zip`, `2_anomaly_detector/results`, `hydra_outputs`) are gitignored and
  are copied between machines manually (e.g. `rsync`), not through git. Only the final CSVs under `results/` are tracked.
- `conf/config.yaml` and `2_anomaly_detector/conf/config.yaml` are per-machine (gitignored); create each from its
  `.example` on both machines.
- On the cluster, run heavy jobs through the cluster's batch scheduler, not on the login node. See the
  [LNGS HPC user guide](https://confluence.infn.it/spaces/LHCUG/pages/473366551/LNGS+HPC+Cluster+User+Guide).
- Agents on the local machine have no SSH key for the cluster; ask the user to run cluster-side commands.

## Code navigation

The repo is indexed by CodeGraph (`.codegraph/`). Use `codegraph_explore` (MCP) or
`codegraph explore "<symbols or question>"` before grep/Read to locate and understand code.

## Layout and pipeline

```
1_synthetic_data_generator  →  process_synthetic_data_for_running_mts_detectors.py  →  2_anomaly_detector  →  3_metric_calculator
   (X, L, DL)                     (per-batch CSVs + datasets.json)                       (S, DCM)              (VUS-PR, IndepNDCG, aVUSi)
```

| Path | Role |
|---|---|
| `1_synthetic_data_generator/` | README only; data comes from the external extended synthsensor repo |
| `process_synthetic_data_for_running_mts_detectors.py` | Converts generated zips into detector-ready CSVs |
| `2_anomaly_detector/` | Detectors (`detectors/*Detector.py`, models in subfolders), `runner.py`, `runner_for_avg_ens.py` |
| `3_metric_calculator/metrics/` | Metric implementations: `ffvus/` (VUS-PR), `interpretability_metrics.py` (`IndependentNDCG`, `AVUSI`) |
| `3_metric_calculator/synthetic_*.py` | Batch metric computation and result merging |
| `main.py` | Self-contained demo: generate toy data, compute the 3 metrics, plot the VUSi curve |
| `reproduce_results/` | Notebook + scripts that regenerate paper figures from `results/` |
| `results/` | Pre-computed CSVs (`settings_six`, `smd`) — inputs for the figures, do not regenerate casually |
| `conf/` | Root Hydra config (`config.yaml.example` → copy to `config.yaml`) |
| `aVUSi_overleaf/` | Paper sources (separate git project, gitignored here; do not edit unless asked). Build the PDF into `aVUSi_overleaf/out/` (`latexmk -pdf -outdir=out main_ECML_PKDD.tex`, ignored by that repo) |

Notation used throughout code and docs: `X` (T, d) series, `L` (T,) labels, `DL` (T, d) dimension-wise
labels, `S` (T,) anomaly scores, `DCM` (T, d) dimension contribution matrix (rows softmax/L1-normalized).
Hyperparameters: `k` (NDCG cutoff), `w` (smoothing window), `M` (number of sensitivity levels).

Measure taxonomy (use these terms in code, figures, captions and answers):
- **Base measures for accuracy:** VUS-PR, AUC-PR.
- **Base measure for interpretability:** NDCG@k (IndepNDCG).
- **Combined measures (accuracy and interpretability):** aVUSi, AddC (arithmetic mean of VUS-PR and NDCG@k),
  HarC (harmonic mean of VUS-PR and NDCG@k).

"The base measures" means one accuracy and one interpretability measure (e.g. VUS-PR and NDCG@k), never aVUSi.
Stored names carry every parameter (`3_metric_calculator/metrics/names.py`): `VUS_PR-L64`, `NDCG-k5-w10`,
`AVUSI-k5-w10-M50-L64`, `ADDC-k5-w10-L64`, `HARC-k5-w10-L64`.

Detector colours (`3_metric_calculator/metrics/plot_style.py`, the single source; `tests/test_plot_style.py` checks
that this table matches it). Every figure that draws a line or marker per detector uses these colours, and the markers
of `DETECTOR_MARKERS` unless the marker encodes something else (e.g. w); import them, never redefine them. Box plots
keep the paper's role colours (grey detectors, orange `#FF7133` AvgEns box, white Oracle).

| Algorithm | Label | Colour | Marker |
|---|---|---|---|
| `hbos` | HBOS | `#1f77b4` | `o` |
| `denoising_auto_encoder` | DAE | `#2ca02c` | `s` |
| `cblof` | CBLOF | `#d62728` | `^` |
| `random_black_forest` | RBF | `#17becf` | `D` |
| `auto_encoder` | AE | `#9467bd` | `p` |
| `tran_ad` | TranAD | `#8c564b` | `h` |
| `omni_anomaly` | OmniAno. | `#e377c2` | `v` |
| `mtad_gat` | MTAD-GAT | `#7f7f7f` | `<` |
| `copod` | COPOD | `#bcbd22` | `>` |
| `encdec_ad` | EncDec | `#b33c00` | `*` |
| `avg_ens` | AvgEns | `#ff7f0e` | `X` |

## Setup and running

- Python 3.11; `pip install -r requirements.txt` (PyTorch 2.1, TensorFlow 2.15, numpy < 2).
- There is no package install. Modules import siblings by bare name
  (`from metrics...`, `from utils import ...`, `from detectors...`), so the module directory must be on
  the import path:
  - `main.py` imports `metrics.*`, which lives in `3_metric_calculator/` →
    `PYTHONPATH=3_metric_calculator python main.py`
  - Module 2 scripts: `python 2_anomaly_detector/runner.py` (script dir is on the path automatically).
  - Module 3 scripts: `python 3_metric_calculator/synthetic_recompute_metrics.py`, then `synthetic_merge_results.py`.
- Both `2_anomaly_detector/utils.py` and `3_metric_calculator/utils.py` exist with different contents;
  be careful which one an import resolves to.

## Tests

- Run from the repo root: `python -m pytest` (`pytest.ini` sets `testpaths = tests`; `-m "not slow"` skips
  the regression test). The local dev env is the conda env `tf_gpu`
  (`/home/thudth/miniconda3/envs/tf_gpu/bin/python -m pytest`).
- `tests/conftest.py` puts `3_metric_calculator/` on `sys.path` and forces CPU (`CUDA_VISIBLE_DEVICES=""`).
- `tests/test_metrics.py` covers DCM smoothing, FFVUS (VUS-PR), `IndependentNDCG` and `AVUSI`: result shape,
  boundedness, and the paper's consistency/monotonicity properties.
- `test_readme_demo_values_unchanged` pins the README demo (seed 42): VUS-PR 0.6933, IndepNDCG 0.8181,
  aVUSi 0.8859 — the same numbers as in `figures/usage_in_readme/vusi_curve.png`. If an intentional change to the
  metrics moves them, update the test, the figure and the README together; otherwise treat a failure as a bug.
- Don't weaken a property test to make it pass; a failing property is a finding to report.

## Configuration (Hydra)

Two separate configs, both gitignored (only `*.example` is tracked):

- `conf/config.yaml` — used by `process_synthetic_data_for_running_mts_detectors.py` and Module 3 scripts
  (`config_path="../conf"`). Key: `mts_running_dataset`, `parameter_sensitivity_analysis.datasets.*`.
- `2_anomaly_detector/conf/config.yaml` — used by `runner.py` / `runner_for_avg_ens.py`.
  Keys: `mts_running_dataset`, `mts_running_detector`, `executionType` (`train` | `test` | `all`).

`get_project_root()` differs per module: in `2_anomaly_detector/utils.py` it returns `2_anomaly_detector/`,
in `3_metric_calculator/utils.py` it returns the repo root. Paths in each config are relative to that root.
Hydra writes run dirs to `hydra_outputs/` (gitignored).

Never commit `config.yaml` files, generated data (`*/data`, `*/zip`), or `2_anomaly_detector/results`.

## Conventions and gotchas

- New detectors: subclass `detectors.Detector.Detector` (implement `name`, `_init_model`, `train`,
  `predict`), register in `init_detector()` in `2_anomaly_detector/runner.py`, add to
  `mts_supported_detectors` in config, and to `based_detector_map` in
  `reproduce_results/plot_figures_for_the paper.py` if it should appear in figures.
- `predict()` must output both `S` and a per-timestamp normalized `DCM`
  (see `utils.transform_to_dimension_contribution`).
- In `init_detector()`, `omni_anomaly` and `gdn` currently instantiate `TranADDetector` — preserve or fix
  deliberately, don't change silently.
- `IndependentNDCG` / `AVUSI` sweep hyperparameter grids and return dicts keyed by `(k, w)` /
  `(k, w, M)` with `value` and `computation_time` fields. Keep that return shape — results CSVs and the
  plotting code depend on it.
- Note the space in `reproduce_results/plot_figures_for_the paper.py`; quote the path.
- Keep numeric behavior of the metrics stable: paper numbers in `results/` were produced with the current code.
- Keep `README.md`, module READMEs and `reproducible_notes` in sync when changing commands, paths, or outputs.

## Git

- Work on a branch, not `main`, for non-trivial changes; commit only when asked.
- Do not add `Co-Authored-By: Claude` (or similar AI attribution) lines to commits or PRs.
