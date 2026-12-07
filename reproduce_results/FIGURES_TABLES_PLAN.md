# Plan: a script for every figure, panel and table in the manuscript

Goal: every figure and data table in `aVUSi_overleaf/main_ECML_PKDD.tex` can be regenerated from this repository
with one command. Composite figures count panel by panel: each plot embedded in a figure needs its own script.

Status of 2026-12-03 (after `plot_synthetic_scenarios.py`, commit `3f8b291`).

## 1. Definition of done

An item is done when all of the following hold:

1. A script under `reproduce_results/` writes the file **under the exact name and format the manuscript includes**
   (vector PDF for plots; PNG only for heatmaps/raster content, at ≥ 600 dpi).
2. All inputs it reads are tracked in git (`results/`, `reproduce_results/*_data/`) or produced by an earlier
   documented pipeline step. No paths outside the repo, no hard-coded user paths.
3. Fixed seeds; the output is identical across runs.
4. Tables: every number equals the manuscript table. Figures: same data and layout as the manuscript version
   (checked visually; small styling differences are accepted only if the manuscript is then switched to the
   regenerated file).
5. The item is listed in `reproduce_results/manifest.yaml` (see Phase 0), and `README.md` /
   `reproducible_notes` explain how to run it.

Hand-assembled composites (draw.io: Fig. 1, Fig. 2) are accepted if (a) the `.drawio` source is tracked and
(b) every plot panel inside them is produced by a script per the rules above.

## 2. Inventory (manuscript → panels → code)

✅ done · ⚠️ related code exists, output differs · ❌ no code found · — no code needed

| ID | Manuscript item | Panels | Code today | Status | Action (phase) |
|---|---|---|---|---|---|
| F1 | Fig. 1 motivating example (`avusi-motivation.pdf`, draw.io) | composite | no `.drawio` source | ❌ | track `.drawio` source (P5) |
| F1a | (a) MTS example, 10 dims with DL | 1 | `plot_motivating_example.py` (ported from MuMSAD paper_demo `plot_batch_df_and_detector_scores`; (a) and (b) are one image) | ✅ | re-embed in draw.io (P5) |
| F1b | (b) GT + S/I sequences of DAE, RBF, TranAD | 1 | `plot_motivating_example.py` (same image as F1a) | ✅ | re-embed in draw.io (P5) |
| F1c | (c) measure table (VUS-PR, NDCG@k, AddC, aVUSi; Worst/Top-1/Top-2) | 1 | `plot_metrics_for_a_single_time_series()`; numbers match, header now uses manuscript notation (NDCG@k, AddC) | ✅ | re-embed in draw.io (P5) |
| F2 | Fig. 2 aVUSi pipeline (`avusi_smoothing_optional.pdf`, draw.io) + Alg. 1 | composite | no `.drawio` source | ❌ | track `.drawio` source (P5) |
| F2a | L / S / I, PS^m and VUSi curve inside Fig. 2 | 1 | `plot_figures_for_avusi_pipeline.py` → `avusi_illustration.png`, pixel-identical to the embedded image | ✅ | none |
| F3 | Fig. 3 DCM heatmaps (w = 0, 2, 5, 10) + NDCG@2, RBF, batch 999, t ∈ [3500, 4000] | 4 × 2 | `plot_dcm_heatmap.py` (ported from MuMSAD `plot_smoothing_dcm.py`), inputs in `settings_six_data/synthetic_batch_999/` | ✅ | manuscript switched to the generated PDF |
| F4 | Fig. 4 synthetic scenarios | 1 | `plot_synthetic_scenarios.py` | ✅ | manuscript switched to the generated PDF |
| F5 | Fig. 5 VUSi curves DAE / TranAD / RBF, batch 999 | 3 | `plot_vusi_curve()` → `vusi_curve_for_time_series_<id>_in_<ds>.png` | ⚠️ | output name + PDF (P1) |
| F6 | Fig. 6 average rankings, Synthetic / SMD / ASD | 3 | `plot_combined_average_ranking()` | ✅ | manuscript switched to the generated PDF |
| F7 | Fig. 7 Kendall τ between detector rankings by VUS-PR / NDCG@k / aVUSi, 3 datasets | 3 + colour bar | `plot_kendall_tau_heatmap()` (ported from MuMSAD; τ per series between detector rankings, averaged) | ✅ | manuscript switched to the generated PDF |
| F8 | Fig. 8 aVUSi sensitivity to k (top) and M (bottom), 3 datasets | 2 × 3 | `plot_avusi_sensitivity_horizontal()` | ✅ | manuscript switched to the generated PDF |
| F9 | Fig. 9 computation time vs k (log) and M (linear), 3 datasets | 2 × 3 | `plot_computation_time_horizontal()` | ✅ | manuscript switched to the generated PDF |
| F10 | Fig. 10 (App.) synthetic data example, sensors 1–2 with anomaly types | 2 | screenshot of the synthsensor Shiny app (`R/app_synth.R`); parameters/seed unknown | ❌ | left as is (authors' decision) |
| T1 | Table 1 accuracy-measure overview | — | literature table | — | none |
| A1 | Alg. 1 pseudocode | — | — | — | none |
| T2 | Table 2 dataset summary (#series, #dims, avg length, AL, AR) | — | `make_dataset_summary_table.py` (from `results/*/series_information.csv`; lengths rounded to integers, AR to 2 decimals) | ✅ | manuscript `\input`s the generated table |
| T3 | Table 3 scenario metrics | — | `plot_synthetic_scenarios.py`, all cells match | ✅ | manuscript uses the generated `.tex` |
| TA | Appendix table: synthetic generation parameters | — | `make_synthetic_parameters_table.py` (from `1_synthetic_data_generator/config/settings_six.yaml` + generator constants) | ✅ | manuscript `\input`s the generated table; values corrected to the settings_six config |

Totals: 10 figures = 12 plot items (F1a–c, F2a, F3–F10) with 36 sub-plots, plus 2 draw.io sources (F1, F2);
3 data tables (T2, T3, TA). Done: F4, T3. Partial: F1c, F2a, F5, F6, F8, F9, TA. Missing: F1a, F1b, F3, F7,
F10, T2, and both draw.io sources.

## 3. Phases

### P0 — Infrastructure (prerequisite for everything else)

- `reproduce_results/manifest.yaml`: one entry per ID above with `manuscript_file`, `script`, `function`,
  `output`, `inputs`, `status`.
- `reproduce_results/make_all.py`: runs every entry (or `--only F5 F8`), writes to `combined_figures/`.
- `reproduce_results/check_coverage.py`: parses the manuscript's `\includegraphics` / `\input{tables/…}` (path
  passed as argument — `aVUSi_overleaf/` is a separate repo) and reports items missing from the manifest or
  whose output does not exist; for tables, diffs the numbers.
- Per-series inputs for F1a/F1b/F3/F5: export a small, tracked extract for `synthetic_batch_999`
  (X, DL, S and DCM of the shown detectors, 10 dims × 8000 steps ≈ a few MB as compressed CSV/NPZ) into
  `reproduce_results/settings_six_data/batch_999/`. Today these exist only in gitignored `*/data`, `*/zip` and
  `2_anomaly_detector/results` → export on the machine that has them.
- Move hard-coded values (`DATASET_NAMES`, output names) into one place so ASD can be switched on later.

### P1 — Quick wins with existing code and data (local, no cluster)

- F5: parameterise `plot_vusi_curve()` output name/format → `vusi_curve_for_time_series_synthetic_batch_999.out.pdf`.
- F8: add `only_metric='avusi'`, horizontal layout and `params=['k','m']` to the sensitivity function.
- F9: horizontal layout with `params=['k','m']`, log y-axis for k, linear for M.
- F6: `_vus` variant (VUS-PR as the accuracy base) of the ranking plot.
- F1c: compare the table renderer with panel (c); add Worst/Top-1/Top-2 colouring if missing; export PDF.
- F2a: compare `avusi_illustration.pdf` with the plot inside Fig. 2; align parameters if they differ.
- Run on Synthetic + SMD and compare with the manuscript panels.

### P2 — Recover code that produced the current files

- On the cluster: `grep -rlE --include=*.py --include=*.ipynb 'kendall_tau_heatmap|dcm_heatmap_grid|only_avusi|horizontal_params' ~/projects`
  (user runs it; local agents have no SSH). Candidates: F3, F7, F8, F9.
- Locally: port F1a/F1b plotting from `MuMSAD_interpretability/.../figures.ipynb` (cells 14–18) into a
  script, switching from batch 876 to batch 999.
- Whatever is found is moved into `reproduce_results/` as functions, not notebooks.

### P3 — ASD (blocks the three-dataset versions of F6–F9 and T2)

- Copy ASD results from the cluster into `results/asd/` (same layout as `results/smd/`), plus
  `reproduce_results/asd_data/metric_matrix.csv`.
- Add `asd` to `conf/config.yaml.example` (`parameter_sensitivity_analysis.datasets`) and to `DATASET_NAMES`.
- Regenerate F6–F9; compare with the manuscript panels.

### P4 — New scripts where no code exists

- F3 DCM heatmap grid: per-w smoothed DCM (`estimate_dimension_contribution_by_anomaly_score_with_a_buffer`
  + softmax), red boxes on DL, NDCG@2 per timestamp below; inputs from P0 extract.
- F7 Kendall τ: per dataset, τ between per-series values of VUS-PR, NDCG@k, aVUSi (or between detector rankings
  — check against manuscript text first); 3 heatmaps + shared colour bar.
- T2 dataset summary: from `series_information.csv` (+ ASD) → LaTeX table with the manuscript's columns.
- TA synthetic parameters: track the generator config used for `settings_six`; script renders the table.
- F10: re-create in Python from one synthetic series (2 sensors, anomaly types coloured), vector PDF.

### P5 — draw.io composites (F1, F2)

- Locate the `.drawio` sources (diagrams.net / Google Drive / Overleaf history); track them in
  `aVUSi_overleaf/figures/drawio/` (manuscript repo) and note in the manifest which script panel each embeds.
- Re-embed regenerated panels (F1a–c, F2a) and re-export the PDFs.

### P6 — Switch the manuscript to regenerated outputs and verify

- Replace manuscript files with regenerated ones (F4, T3 first), recompile, compare page images.
- Update `manuscript_checklists/04_current_status.md`, `README.md`, `reproducible_notes`, `AGENTS.md`.
- Optional: a `slow` pytest that runs `make_all.py` on the tracked data and `check_coverage.py`.

## 4. Order and effort (rough)

| Step | Items | Needs | Effort |
|---|---|---|---|
| 1 | P0 manifest + runner + coverage check | — | ½ day |
| 2 | P1 F5, F8, F9, F6, F1c, F2a | local data | 1 day |
| 3 | P0 batch-999 extract | machine with generated data | ½ day |
| 4 | P2 recovery (cluster grep, notebook port F1a/F1b) | user on cluster | ½–1 day |
| 5 | P4 F3, F7, T2, TA, F10 | step 3 (+4 if recovered) | 1–2 days |
| 6 | P3 ASD | ASD results from cluster | ½ day once data is here |
| 7 | P5 draw.io, P6 switch + verify | sources, all above | ½ day |

Deadline context: submission window closes 31 Jan 2027 and DAMI's intake cap fills first come, first served;
steps 1–2 and 5 do not depend on the cluster and can start now.

## 5. Open questions for the authors

1. Are the `.drawio` sources of Fig. 1 and Fig. 2 still available (and where)?
2. Was Fig. 3 / Fig. 7 / the "only aVUSi" and "k-m" variants produced on the cluster? (P2 grep)
3. Fig. 7: is τ computed between metric values per series, or between detector rankings?
4. Fig. 10: made with the synthsensor R package or its Shiny demo? Is a Python re-creation acceptable?
5. May the manuscript switch to regenerated figures when styling differs slightly (as for Fig. 4)?
6. Known metric inconsistency to settle first: `AVUSI` in module 3 uses `np.mean` over m, Table 3 and the paper's
   definition use the integral (`np.trapz`). Which one is official?
