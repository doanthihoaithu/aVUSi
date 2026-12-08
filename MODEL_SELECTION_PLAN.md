# Plan: model selection on the Synthetic (settings_six) metric results

Written 2026-12-08. Status: **decisions taken (section 7, 2026-12-08)**; nothing implemented yet. Not for the current
manuscript (`main_ECML_PKDD.tex`) for now.

Goal: train time-series classifiers that pick, for an unseen MTS, the detector (or a weighted top-k set of
detectors) to run, in the style of MSAD (Sylligardos et al., VLDB 2023) as extended in
`/home/thudth/PycharmProjects/MuMSAD_interpretability/3-MSAD`. The extension studied here: **label the series by
VUS-PR, NDCG@k or aVUSi**, and evaluate every selector on all three. The claim to test: a selector trained on
aVUSi picks detectors that are good on accuracy *and* interpretability, while one trained on VUS-PR only is good
on accuracy. That is the TwinSelector idea in the commented-out parts of `aVUSi_overleaf/main_ECML_PKDD.tex`.

## 1. What 3-MSAD does (studied 2026-12-08)

Workflow, Hydra-configured, one slurm script per step:

| Step | 3-MSAD script | What it does |
|---|---|---|
| 0 | `run_oracle.py`, `run_avg_ens.py` | Oracle = per-series argmax of the metric over the 10 detectors; AvgEns = mean S, DCM weighted by S_j/ΣS, metrics recomputed |
| 1 | `create_windows_dataset_for_mts.py` | z-normalise every dimension, cut non-overlapping windows of w ∈ {16,32,64,128,256}; each window (w×d) gets the **series** label = argmax detector of the label metric |
| 2 | `split_train_test_data.py` | split **by series**, stratified on the label |
| 3 | `generate_features.py` | tsfresh "minimal" features (on the flattened window) |
| 4–7 | `train_rocket.py`, `train_feature_based.py`, `train_deep_model.py`, `train_transformer_model.py` | MiniRocket+SGD; knn/svc/tree/RF/mlp/adaboost/bayes/qda; ResNet/ConvNet/InceptionTime; 4 SiT variants |
| 8 | `merge_scores.py` | majority vote over windows → one detector per series; its stored metric is **looked up** |
| 9 | `eval_combine_detectors*.py` | per-series detector weights (mean probability or vote share, top-k kept), fused S = weighted mean of S_j, fused DCM = Σ_j w_j S_j DCM_j / Σ w_j S_j; metrics **recomputed** on the fused S/DCM |

Problems found there that the port fixes rather than copies:
- No seed in the split (not reproducible); a **different split per label metric**, so selectors trained on different
  metrics are tested on different series; train size hard-coded to 0.3 (config value ignored).
- No separate test set: the validation set is used for early stopping, checkpoint choice and as the test set.
- ROCKET "probabilities" are `decision_function` values (can be negative) in the combine step.
- The interpretability k in the combine step is derived from the number of detectors instead of from d.
- AvgEns loader appends partial arrays on a failed read (misaligned series); several dead functions in `utils/utils.py`.
- Its metrics are HitRate@k / conditional HitRate; **no NDCG@k, no aVUSi**. Nothing in `3-MSAD/results_mts/` uses the
  current 10 detectors or settings_six, so no result there can be reused.

## 2. What aVUSi already has

- 10 base detectors with S and DCM for **all 1,390** settings_six batches
  (`2_anomaly_detector/results/settings_six/merged_results/<alg>/<s>.csv/*.gz`); X, L, DL in
  `2_anomaly_detector/data/mts/settings_six/semisupervised/`.
- Per-series metrics at the defaults (k = 5, w = 10, M = 50): 973 paper batches in `recomputed/default/results.csv`
  (matches `results/settings_six/results.csv`), 417 others in `recomputed/default-non-paper/results.csv`
  (computed 2026-12-08). → **one label table for 1,390 series × 10 detectors × 3 metrics.**
- AvgEns S/DCM and metrics for all 1,390 batches (the 417 built on 2026-12-08 with
  `2_anomaly_detector/build_avg_ens_scores.py`, identical to the paper's AvgEns construction).
- Metric code (`3_metric_calculator/metrics/`) and the recompute worker (`recompute_metrics.compute_one`) that the
  combine step can reuse unchanged.
- `tf_gpu` env already has sktime 0.40, tsfresh 0.21, torch 2.6, sklearn 1.5, hydra 1.3 (3-MSAD pinned sktime 0.15 /
  torch 1.13: APIs to check during the port, MiniRocket multivariate in particular).

## 3. Design

New module `4_model_selection/` in this repo (pipeline order 1 → 2 → 3 → 4), code **ported and slimmed** from 3-MSAD,
reading the aVUSi layout directly — no conversion into the 3-MSAD folder layout, no dependency on that repo.

```
4_model_selection/
  README.md
  build_labels.py          metrics table (1,390 × 10 × {VUS-PR, NDCG@5, aVUSi}) → labels + one fixed split
  make_windows.py          z-normalised windows (N, d, w) for each w, saved as .npz per w
  features.py              tsfresh minimal features per window (feature-based selectors)
  train_selectors.py       --family {rocket, feature, deep, transformer} --label {vus_pr, ndcg, avusi} --w ...
  predict.py               window probabilities on the test series → per-series probabilities (saved)
  evaluate_selection.py    top-1 (vote / mean prob.) → metric lookup; baselines
  evaluate_combination.py  top-k fusion of S/DCM → recompute VUS-PR, NDCG, aVUSi (reuses compute_one)
  models/                  ResNet, ConvNet, InceptionTime, SiT (ported from 3-MSAD/models)
results/settings_six/model_selection/   tracked final CSVs only (inputs of figures/tables)
```

Decisions inside the design (proposed, see section 7 for the open ones):
- **Labels**: per series, argmax over the 10 detectors of each label metric; ties → lower detector index (fixed
  order in one constant), logged with their count. Rows with a NaN metric excluded and counted.
- **Split (decided)**: the **973 paper batches train the selectors**, the **417 non-paper batches are the test set**
  (touched once, for the final evaluation on VUS-PR, NDCG@5 and aVUSi). Inside the 973: train 80 % / val 20 %, by
  series, stratified on the label, fixed seed, **the same split for all three label metrics** (val for early
  stopping and model choice only). Saved as `results/settings_six/model_selection/split.csv` (tracked).
  Checked 2026-12-08: the 417 come from the same generator as the 973 (ids interleaved 0–1389; same length,
  anomaly ratio and anomalous-dimension distributions), so they are an i.i.d. held-out set.
- **Windows**: per-dimension z-normalisation over the series, non-overlapping, w ∈ {16, 32, 64, 128, 256} as in
  3-MSAD (series are 5–8k long → ~25–500 windows each; ~150k windows at w = 64). Every window carries the series label.
- **Selectors (decided: all families)**, run in this order: 1) ROCKET (MiniRocket + logistic, real probabilities via `predict_proba`),
  feature-based (the 8 classic classifiers on tsfresh minimal); 2) ResNet, ConvNet, InceptionTime;
  3) SiT transformers (`sit_conv_patch`, `sit_linear_patch`, `sit_stem_original`, `sit_stem_relu`). Each trained 3
  times (one per label metric).
- **Series decision**: majority vote and mean probability, both reported.
- **Evaluation 1 — selection (lookup)**: the chosen detector's stored VUS-PR, NDCG@5 and aVUSi on the test series.
- **Evaluation 2 — combination (recompute)**: top-k weights (k ∈ {1, 2, 3}, renormalised), fused S/DCM as in
  3-MSAD, the three metrics recomputed with `metrics/` at the defaults. Single GPU process (multi-worker GPU gave
  wrong values, see `RECOMPUTE_AND_STORAGE_PLAN.md`), or CPU workers / the cluster for large runs.
- **Baselines on the same test series**: each single detector, best detector on average (chosen on train), AvgEns
  (stored for all 1,390 batches), Oracle per label
  metric, and random selection.
- **Output**: one long CSV per evaluation: `series, label_metric, selector, w, decision, k, VUS_PR, NDCG, AVUSI`
  (+ inference time); figures: boxplots per metric (like 3-MSAD `plot_results_current.py`) and the
  accuracy–interpretability plane (mean VUS-PR vs mean NDCG per selector × label metric).

## 4. Steps

| # | Step | Check that closes it |
|---|---|---|
| M0 ✅ 2026-12-08 | Decisions in section 7; branch `model-selection` from `recompute-measures-and-storage` | — |
| M1 | `build_labels.py`: merge the two recomputed tables, labels per metric, class distribution, split | 1,390 series (973 train/val + 417 test); label counts per subset; same split for all metrics; tests for ties/NaN |
| M1 ✅ 2026-12-08 | Done: `4_model_selection/build_labels.py` → `results/settings_six/model_selection/{split,metrics}.csv`; train 778 / val 195 / test 417; ties: 10 (VUS-PR), 54 (NDCG), 10 (aVUSi); no missing values. Same label under VUS-PR and aVUSi for 51.9 % of the series, NDCG and aVUSi 53.1 %. Windows for w = 32 only (`make_windows.py`): 284,158 windows (train 158,753 / val 40,488 / test 84,917), 157–250 per series. `mtad_gat` is never the label in train (0–1 series per set): effectively a 9-class problem; `hbos`, `copod`, `denoising_auto_encoder` have ≤ 2 train series under some labels | `tests/test_model_selection.py` (7 tests) green |
| M2 | Baselines (no training): single detectors, best-on-train, Oracle, random, AvgEns on test | Oracle ≥ every selector by construction; AvgEns values on paper test series equal `results/` |
| M2 ✅ 2026-12-08 | Done: `4_model_selection/evaluate_baselines.py` → `baselines_{per_series,summary}.csv`. Test means (VUS-PR / NDCG / aVUSi): oracle:VUS_PR .595/.715/.661, oracle:NDCG .463/.843/.656, oracle:AVUSI .551/.806/.719; best_train:VUS_PR (tran_ad) .502/.774/.595; best_train:NDCG = best_train:AVUSI (random_black_forest) .384/.776/.624; AvgEns .415/.743/.657; random .322/.579/.441. Headroom over the best no-selector choice: +.093 VUS-PR, +.067 NDCG, +.062 aVUSi (AvgEns is the strongest baseline on aVUSi). The aVUSi oracle beats every single detector on all three measures, the VUS-PR oracle loses NDCG (.715 < .776) and the NDCG oracle loses VUS-PR (.463) | oracle = per-series max, random = per-series mean (test) |
| M3 | `make_windows.py` + `features.py` | shapes (N, d, w); no window crosses series; z-norm unit test |
| M4 | ROCKET + feature-based, 3 labels × 5 w | val/test accuracy table; runs in minutes–hours locally |
| M5 | `evaluate_selection.py` (lookup) + figures | test-only numbers; selector vs Oracle/AvgEns/best single |
| M4/M5 (ConvNet only) 2026-12-08 | `train_deep.py --model convnet --window-size 32` + `evaluate_selection.py`. 3-MSAD settings (balanced class weights, lr 1e-5) fail here: weights up to 48 for classes with 2 train series → overfits them, val loss rises from epoch 0, aVUSi selector val .594 < random_black_forest .639. Chosen **on val** (aVUSi label): sqrt class weights, lr 1e-3 (`--tag sqrtw-lr1e-3`); then trained for the 3 labels and evaluated once on test. Test (vote; VUS-PR / NDCG / aVUSi): VUS_PR selector .527/.707/.596 (+.025 VUS-PR over tran_ad, 30 % of the oracle headroom); AVUSI selector .480/.735/.649 (+.025 aVUSi over random_black_forest, just below AvgEns .657); NDCG selector .415/.774/.588 (no gain: best epoch 0, did not learn). Next: other selector families, the NDCG label, top-k combination (M6) | val used for every choice; test read once per configuration |
| M6 | `evaluate_combination.py` (fusion + recompute), first for the best w per family | fused k = 1 equals the lookup of M5 (consistency test) |
| M6 (ConvNet only) 2026-12-08 | `evaluate_combination.py` (self-check: k = 1 gives the detector's values to 1e-16, uniform weights give AvgEns to 2e-6). Val grid: 3 ConvNet selectors × {average, vote} × k ∈ {2, 3}, plus static baselines (uniform mix of the k best detectors on train, `static_<M>`). Best on val for every selector: average, k = 3; best static: top-3 by train VUS-PR = TranAD + AE + RBF. **Test** (VUS-PR / NDCG / aVUSi): selector VUS_PR .575/.805/.751, selector AVUSI .544/.817/.752, selector NDCG .518/.819/.737, **static TranAD+AE+RBF .549/.819/.758**. Top-3 mixing lifts aVUSi far above single selection (.649) and above the single-detector oracle (.719), but the gain comes from mixing, not from the selector: the static mix is as good or better on NDCG and aVUSi (Wilcoxon vs static: selector AVUSI −.006 aVUSi, p = 6e-4); the selector only adds VUS-PR (selector VUS_PR +.026, p = 2e-8, at −.014 NDCG) | choices on val; test read once |
| M4–M6 ROCKET 2026-12-08 | `train_rocket.py`: MiniRocket (10,000 kernels) features cached once (11 GB, gitignored). The 3-MSAD classifier (SGD one-vs-rest, scaler without centring) diverged and gave NaN probabilities → softmax logistic regression in PyTorch (standardised features, Adam). Chosen on val (aVUSi label): sqrt class weights, weight decay 1e-2, 10 epochs (best epoch 6–9; 30 epochs no better). Test, one detector (vote): AVUSI .498/.731/.655, VUS_PR .528/.705/.596, NDCG .422/.773/.589 — same choices and values as ConvNet. Top-3 (average, best on val for all three): AVUSI .545/.815/.750, VUS_PR .571/.773/.725, NDCG .506/.814/.728; vs static TranAD+AE+RBF (.549/.819/.758) no significant gain on aVUSi (−.008, p = .3), VUS_PR selector +.022 VUS-PR at −.045 NDCG. Conclusion for w = 32: both families learn the same two-way choices; neither beats the static mix on interpretability | choices on val; test read once |
| M6 weighting mechanisms 2026-12-08 | `vote` top-3 also run on test for the 6 selectors (on val vote is best at k = 3 for 5/6, k = 2 = k = 3 for the 6th). Test (VUS-PR / NDCG / aVUSi), avg vs vote top-3: ConvNet AVUSI .544/.817/.752 vs .513/.793/.723; ROCKET AVUSI .545/.815/.750 vs .542/.811/.745; ConvNet VUS_PR .575/.805/.751 vs .563/.741/.669; ROCKET VUS_PR .571/.773/.725 vs .567/.744/.696; ConvNet NDCG .518/.819/.737 vs .436/.804/.671; ROCKET NDCG .506/.814/.728 vs .494/.813/.719. `average` is better or equal everywhere: vote shares concentrate on 1–2 detectors, so vote top-3 mixes fewer detectors. Figures: `figures/model_selection/boxplots_test_{ConvNet_vs_ROCKET,convnet_w32_sqrtw-lr1e-3,rocket_w32_sqrtw-wd1e-2}_vote_with_ensembles.{pdf,png}` | — |
| M7 | Deep models (GPU), then the 4 SiT variants | early stopping on val only |
| M8 | Tests (`tests/test_model_selection.py`), README/`reproducible_notes`/AGENTS.md | `pytest -m "not slow"` green |

Cost: windows/features and classic selectors run locally. Deep models: 3 models × 3 labels × 5 w = 45 runs (~150k
windows each at w = 64) → GPU locally or the cluster. Combination: 417 test series × each (selector, w, label,
decision, k) needs a recompute (~0.5–1 s/row on one GPU) — restricting to the best w per selector keeps it to
a few hours; the full grid goes to the cluster.

## 5. What is reused from 3-MSAD

Copied with attribution (MIT licence, MSAD authors): model definitions and configs (`models/`), the deep training loop
(`utils/train_deep_model_utils.py`), the window cutting, the fusion formulas (`utils/utils.py:146-294`), and the
plotting layout. Rewritten: data loading (aVUSi layout), labels/split, ROCKET probabilities, metric computation
(aVUSi `metrics/` instead of HitRate).

## 6. Risks

- Class imbalance: some detectors may never be best under a metric → few-class labels; report class distribution and
  balanced accuracy, use class weights.
- Labels from argmax are noisy when two detectors are close; consider reporting the "regret" (Oracle − selected) as
  the main number rather than classification accuracy.
- Synthetic only: no claim about SMD/ASD (28 / 12 series are too few to train a selector).

## 7. Open decisions (for the authors)

Decided by the authors on 2026-12-08:
1. **Series set**: all 1,390 batches — the 973 paper batches for training/validation, the 417 non-paper batches
   (metrics in `recomputed/default-non-paper/`) as the test set for every measure.
2. **Label metrics**: all three — VUS-PR, NDCG@5 and aVUSi.
3. **Selectors**: all families — ROCKET, feature-based (8 classifiers), deep (ResNet, ConvNet, InceptionTime) and
   transformer (4 SiT variants).
4. **Paper**: not in the current manuscript for now.
