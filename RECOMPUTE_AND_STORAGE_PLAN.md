# Plan: free disk space and recompute the measures from the raw scores

Branch: `recompute-measures-and-storage` (from `main` @ `baac708`). Written 2026-12-08.

Goal: (A) free disk space by removing exact duplicates only — **all 1,390 Synthetic batches are kept, including the
417 not used in the paper (authors' decision, 2026-12-08)**; (B) recompute VUS-PR, NDCG@k and aVUSi for Synthetic, SMD and ASD from the scores (S, DCM) and labels
(L, DL) fetched from the cluster, and show that the result equals `results/<ds>/results.csv`, the input of every
paper figure and table.

## 0. Starting point (measured 2026-12-08)

- Disk: 576 GB, **27 GB free (96 % used)**.
- Fetched with `2_anomaly_detector/fetch_scores_from_hpc.sh` (scores) and `fetch_data_from_hpc.sh` (data), both
  checked against the cluster file lists (names + sizes). Everything below is gitignored and can be fetched again.

| Local path | Size | Needed for the recompute? |
|---|---|---|
| `2_anomaly_detector/results/settings_six/merged_results` | 19.4 GB | 973 paper batches yes; 5.4 GB are the 417 batches outside the paper set (base detectors have 1,390 batches, AvgEns 973) — **kept** |
| `2_anomaly_detector/results/smd` | 8.2 GB | yes (S/DCM per detector, `scores/` for AvgEns + 6 scenarios) |
| `2_anomaly_detector/results/asd` | 0.2 GB | yes |
| `2_anomaly_detector/data/mts/settings_six/semisupervised` | 2.2 GB | yes for the 973 paper batches; 0.65 GB outside the paper set — **kept** |
| `2_anomaly_detector/data/mts/settings_six/unsupervised` | 2.2 GB | **no** — byte-identical to `semisupervised/` (2,780/2,780 files `cmp`-equal) |
| `2_anomaly_detector/data/mts/settings_six/Archive.zip` | 0.85 GB | **no** — zip of `semisupervised/` (2,787 entries: 1,390 × X + labels, train, json) |
| `2_anomaly_detector/data/mts/{smd,asd}` | 0.5 GB | yes (labels); the `*_train.csv` (0.2 GB) only for re-running detectors |

Input check already done (no computation): for every paper series and every algorithm in `results/<ds>/results.csv`
the S, DCM and labels exist and have the same length — Synthetic 11 × 973, SMD 17 × 28 (10 detectors, AvgEns,
6 scenarios), ASD 11 × 12. A spot check (3 Synthetic batches × HBOS/RBF/TranAD, k=5, w=10, M=50) reproduced
`results.csv` to ≤ 6e-8.

## Part A — storage

Rule: **keep every Synthetic batch** (scores, DCM, X and labels of all 1,390 batches), whether or not the paper uses
it. Only exact duplicates are removed. Nothing is deleted before the check in its row has passed; every step is
reversible by re-running a fetch script.

| Step | Action | Frees | Check before deleting |
|---|---|---|---|
| A1 ✅ 2026-12-08 | Deleted the 2,780 CSVs in `data/mts/settings_six/unsupervised/`; **kept `unsupervised/datasets.json`** (171 KB, the only non-duplicate: the batch index without `train_path`, written by `process_synthetic_data_for_running_mts_detectors.py`; no Python code reads it) | 2.2 GB | each CSV deleted only after `cmp` with `semisupervised/` (2,780/2,780 identical) |
| A2 ✅ 2026-12-08 | Deleted `data/mts/settings_six/Archive.zip` | 0.85 GB | CRC32 of all 2,785 file entries equal to the local files, none missing |
| A3 ✅ 2026-12-08 | Teach `fetch_data_from_hpc.sh` to skip the duplicates removed in A1–A2 (`EXCLUDE` patterns, default `settings_six/unsupervised/*.csv` and `*.zip`) so a re-fetch does not bring them back | — | dry run (`DRY_RUN=1`) shows the reduced totals |
| A5 ✅ 2026-12-08 | On request, deleted the scores and `new_metrics/` of the 6 SMD two-detector scenarios (`{max,min,median,random}_acc_*_interp`; not used in the current manuscript, description commented out). Kept `smd/manual_scenarios/*.csv` (32 KB) and their rows in `results/smd/results.csv` | 3.3 GB | user decision; no generator script in this repo |
| A6 ✅ 2026-12-08 | Gzip every S/DCM file in place with `2_anomaly_detector/compress_scores.py` (stdlib only; each file verified byte-for-byte before the CSV is deleted; `--decompress` undoes it). Readers (`recompute_metrics.py`, `runner_for_avg_ens.py`) fall back to `<file>.gz`; `fetch_scores_from_hpc.sh` skips files kept as `.gz` and can compress after fetching (`COMPRESS=1`) | ASD 0.20 → 0.08 GB, SMD 5.36 → 2.16 GB, Synthetic 19.43 → 8.52 GB (14.2 GB in all; 46 GB free) | default grid recomputed from the .gz for all three: MATCH (ASD, SMD bit-identical to the runs on the plain CSVs) |
| A4 (optional, only if space runs out) | Pack a whole dataset folder that is not in use into `*.tar.zst` (lossless, ~2.7× measured on a DCM file), e.g. SMD while working on Synthetic. All batches stay, only packed | ~60 % of the packed folder | `tar --zstd -tf` lists every file; unpack test; checksums of a sample before deleting the unpacked copy |

Decided against: storing S/DCM as float32 (`.npz`, ~5.7× smaller) — loses ~1e-7 precision, which can move the last
digits of the metrics (AGENTS.md: keep numeric behaviour stable). Changing the on-disk format to `.npz`/`.csv.gz`
(lossless, 2.3–2.8×) would need every reader changed (`runner_for_avg_ens.py`, the recompute script,
`plot_dcm_heatmap.py`, …); only worth it if all data must stay unpacked long term.

Result of A1–A2 (2026-12-08): 3 GB freed, 27 → 30 GB free; `data/mts/settings_six` is now 2.1 GB. Enough for Part B: the recompute writes only small
CSVs (the stored `new_metrics/` folders are 37 MB for Synthetic, 4 MB for SMD, 3 MB for ASD). A4 is the reserve if the disk
fills up later.

## Part B — recompute the measures

### B1. Configuration ✅ 2026-12-08

- `conf/config.yaml` created from `conf/config.yaml.example` (gitignored, per machine): `n_sensors` (10/38/19),
  `parameter_sensitivity_analysis.datasets.*` (defaults k/w/M = 5/10/50 Synthetic, 10/10/50 SMD, 5/10/50 ASD;
  `vus_slope` 64, `vus_n_thresholds` 250).
- The reference grids cannot be rebuilt from the config: they are one-at-a-time sweeps around the defaults
  (Synthetic: k 1–10 at w 10/M 50, w 0–10 at k 5/M 50, M 10–50 at k 5/w 10), SMD has k ∈ {1,3,…,37} plus 10 and
  w up to 20 (the example has max w 10), ASD has two defaults (k = 5 and k = 10). Hence the recompute reads its grid
  from the reference header (`--grid reference`) instead of the config.

### B2. Code ✅ 2026-12-08 — new script `3_metric_calculator/recompute_metrics.py`

Written as a new script instead of patching `synthetic_recompute_metrics.py` (left untouched: it hard-codes
`settings_five` and 4 detectors, reads only the Synthetic layout and resumes from `new_metrics/`).

- `--dataset {settings_six,smd,asd}`; `--grid default` (the one default combination per dataset, from the config)
  or `--grid reference` (every (k, w) / (k, w, M) column found in `results/<ds>/results.csv`).
- `--series paper` (default: the series in `results/<ds>/results.csv`, 973 / 28 / 12) or `all` (every batch on
  disk, 1,390 for Synthetic); `--algorithms` (default: those in the reference); `--n-jobs`, `--limit`, `--gpu`.
- Reads both data layouts (`<ds>/semisupervised/<s>` and `<ds>/<s>/semisupervised/<s>`) and both score layouts
  (`merged_results/<alg>/<s>.csv/…` and `scores/<alg>/<s>.csv[.dimension_contribution]`).
- Each (algorithm, series) is computed in a worker process and written atomically to
  `2_anomaly_detector/results/<ds>/recomputed/<grid>/<alg>/<s>.csv`; existing rows are skipped (resumable), then
  merged into `recomputed/<grid>/results.csv`. Never writes over `new_metrics/` or `results/`.
- Column names follow `results/` (`FFVUS_PR`, `INDEPENDENT_INTERPRETABILITY_NDCG_HIT_K_{k}_W_{w}_SCORE_WITH_SMOOTHING`,
  `INTERPRETABILITY_CONDITIONAL_VOLUMN_PR_WITH_NDCG_HIT_K_{k}_W_{w}_M_{m}_SCORE_COMBINATION_WITH_SMOOTHING`), not the
  `INDEPNDCG_K_…`/`AVUSI_K_…` names the metric classes produce. `PR_AUC` is not recomputed.
- `metrics/` untouched.

### B3. Compare script ✅ 2026-12-08 — `3_metric_calculator/compare_recomputed_results.py`

Merges recomputed and reference on `(algorithm, test_batch_id)`; per metric column reports max |diff|, rows above
`--tol` (1e-6), and values the recompute lost (NaN where the reference has one); `*_computation_time` ignored.
Values that are empty in the reference but recomputed are only counted: the 168 SMD scenario rows have NaN in the
new-style columns (they were scored with the older unsmoothed `INDEPENDENT_INTERPRETABILITY_NDCG_HIT_{1..10}_SCORE`
columns). Exit 1 unless RESULT: MATCH.

Smoke tests (2 series × a few algorithms, default grid): ASD, SMD and Synthetic all MATCH, max |diff| 6e-8 (VUS-PR),
≤ 1.4e-8 (aVUSi), 1e-16 (NDCG).

### B4. Runs, cheapest first

Cost estimate from the `*_computation_time` columns stored in `results/` (sum over all rows, single process;
wall time ≈ CPU time / n_jobs):

| Dataset | VUS-PR | NDCG sweep | aVUSi sweep | Note |
|---|---|---|---|---|
| ASD | ~0 | ~0 h | 4.0 h | 132 rows |
| SMD | ~0 | 1.6 h | 6.0 h | 476 rows |
| Synthetic | ~0 | 2.7 h | **114.8 h** | 10,703 rows |

1. **Default setting only** (k = 5/10/5, w = 10, M = 50 — the values behind Figs. 6 and 7 and Table 2/ranking text):
   `fix_k: True` etc. Roughly 1/20 of the sweep → minutes for ASD/SMD, ~5 CPU-hours for Synthetic → local with
   `n_jobs` = 8.
2. Compare (B3). If equal: the ranking and Kendall-τ results are reproduced.
3. **Full sweeps** (Figs. 8 and 9: k and M sensitivity, computation time): ASD and SMD locally (~10 CPU-hours);
   Synthetic (~115 CPU-hours) on the LNGS cluster through the batch scheduler, as AGENTS.md says for Module 3.
   Computation-time columns will differ (machine-dependent) and are excluded from the comparison; Fig. 9 stays
   based on the stored times.

B4.1/B4.2 done 2026-12-08 (default grid, all paper series): ASD 132, SMD 476, Synthetic 10,703 rows — all MATCH
(max |diff| ≤ 4.8e-7); average ranks (Fig. 6), Kendall τ_b (Fig. 7) and the ranking statements in the text reproduced.
Speed: the stored computation times were measured with CUDA; on CPU a Synthetic row takes ~12 s (≈3 h with 12 workers),
with `--gpu` ~0.5 s. Do **not** run several GPU workers: 12 workers on one GPU gave wrong VUS-PR/aVUSi on 1,412 rows
(up to 0.08 off, cause not found); one GPU process reproduced them exactly. `--gpu` now forces `--n-jobs 1`.

B4.4 (2026-12-08): default grid for the **417 Synthetic batches outside the paper set** —
`recompute_metrics.py --dataset settings_six --series non-paper --gpu`, written to
`recomputed/default-non-paper/` (kept apart from the paper-set folder that is compared with `results/`). 10 base
detectors × 417 = 4,170 rows. No reference exists for them; a CPU recompute of 6 rows matched the GPU values to
≤ 6e-8. AvgEns had no scores for these batches: built with `2_anomaly_detector/build_avg_ens_scores.py --missing`
(mean of the 10 detectors' S, no rescaling; DCM weighted by S_j — reproduces the stored paper AvgEns: S to 3e-8, DCM to
1e-16, metrics on 3 paper batches to ≤ 4e-9; `runner_for_avg_ens.py` as it stands does not: 3 hard-coded detectors and
min-max rescaled S), then `--algorithms avg_ens` → 4,587 rows (11 algorithms × 417).

### B5. Tests and docs

- A `slow` pytest that recomputes 2–3 series per dataset and compares with `results/` (needs the gitignored data →
  skip when absent).
- Update `README.md`, `reproducible_notes`, `3_metric_calculator` README and `AGENTS.md` with the fetch scripts,
  the recompute command per dataset and the compare step.

## Open questions

1. ~~Delete the 417 non-paper Synthetic batches?~~ Decided 2026-12-08: **keep all batches**.
2. AVUSI uses `np.mean` over the M levels in Module 3, while the paper definition / Table 3 use the integral
   (`np.trapz`) — open question 6 in `reproduce_results/FIGURES_TABLES_PLAN.md`. The recompute reproduces whatever
   the code does; settle which one is official before the full sweep.
3. Commit the two fetch scripts (`fetch_scores_from_hpc.sh`, `fetch_data_from_hpc.sh`) on this branch?

## Order of work

A1 → A2 (frees 3 GB, no code) → A3 → B1–B3 → B4.1 on ASD, SMD, Synthetic → B4.2 compare → B4.3 full sweeps → B5.
A4 only if the disk fills up.
