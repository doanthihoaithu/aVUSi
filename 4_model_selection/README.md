# 4_model_selection — choosing a detector per series (Synthetic)

MSAD-style model selection (Sylligardos et al., VLDB 2023; ported from `MuMSAD_interpretability/3-MSAD`) on the
Synthetic (`settings_six`) measures: a classifier looks at windows of an MTS and picks the detector to run. Series are
labelled by VUS-PR, NDCG@5 or aVUSi, so selectors trained on accuracy, interpretability or both can be compared.
Plan and status: [`MODEL_SELECTION_PLAN.md`](../MODEL_SELECTION_PLAN.md).

Data: the 973 paper batches train/validate the selectors, the 417 other batches are the test set.

## Steps done so far

Run from the repository root (conda env `tf_gpu`). Inputs are the recomputed measures
(`3_metric_calculator/recompute_metrics.py`, `--series paper` and `--series non-paper`) and the series in
`2_anomaly_detector/data/mts/settings_six/semisupervised/`.

```bash
python 4_model_selection/build_labels.py                    # labels + split  -> results/settings_six/model_selection/
python 4_model_selection/make_windows.py --window-size 32   # windows         -> 4_model_selection/data/settings_six/
python 4_model_selection/evaluate_baselines.py              # baselines       -> results/settings_six/model_selection/
python 4_model_selection/train_deep.py --model convnet --window-size 32 --label AVUSI \
       --class-weights sqrt --lr 1e-3 --tag sqrtw-lr1e-3     # selector        -> predictions/, training/
python 4_model_selection/train_rocket.py --window-size 32 --label AVUSI --class-weights sqrt --weight-decay 1e-2 \
       --tag sqrtw-wd1e-2                                   # ROCKET selector (MiniRocket features cached, 11 GB)
python 4_model_selection/evaluate_selection.py --set val     # chosen detector's measures vs baselines
python 4_model_selection/evaluate_combination.py --set val   # top-k mixing, measures recomputed (GPU, ~5 s/series)
python 4_model_selection/evaluate_combination.py --set test --from-val
python 4_model_selection/plot_selection_boxplots.py --families ConvNet=convnet_w32_sqrtw-lr1e-3 \
       ROCKET=rocket_w32_sqrtw-wd1e-2                         # boxplots -> figures/model_selection/
```

| Output | Tracked | Content |
|---|---|---|
| `results/settings_six/model_selection/split.csv` | yes | per series: `set` (train 778 / val 195 / test 417), `label_<VUS_PR\|NDCG\|AVUSI>` (detector name), `_id` (class index in `common.DETECTORS`), `n_tied_*` |
| `results/settings_six/model_selection/metrics.csv` | yes | per (series, algorithm), 11 algorithms incl. AvgEns: `VUS_PR`, `NDCG`, `AVUSI` at k = 5, w = 10, M = 50 — the lookup table for evaluating selections |
| `results/settings_six/model_selection/baselines_{per_series,summary}.csv` | yes | val/test values of single detectors, best-on-train, AvgEns, random (expectation) and the per-measure oracles |
| `4_model_selection/data/settings_six/windows_w<w>.npz` | no (366 MB for w = 32) | `X` (N, d, w) float32 z-normalised windows, `series_index`, `start`, `series` |

Labels: argmax over the 10 base detectors, ties to the first in `common.DETECTORS`. Split: train/val stratified on
the aVUSi label, seed 42, the same split for all three label metrics. Windows: each dimension z-normalised over the
series, non-overlapping windows covering the whole series (first window `X[:w]`, the rest from `T % w`).
