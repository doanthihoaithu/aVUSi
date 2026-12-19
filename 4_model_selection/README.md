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
python 4_model_selection/train_deep.py --model convnet --window-size 32 --label AVUSI-k5-w10-M50-L64 \
       --class-weights sqrt --lr 1e-3 --tag sqrtw-lr1e-3     # selector        -> predictions/, training/
python 4_model_selection/train_rocket.py --window-size 32 --label AVUSI-k5-w10-M50-L64 --class-weights sqrt --weight-decay 1e-2 \
       --tag sqrtw-wd1e-2-k1000                             # ROCKET selector (1,000 kernels, features cached, 1 GB)
python 4_model_selection/evaluate_selection.py --set val     # chosen detector's measures vs baselines
python 4_model_selection/evaluate_combination.py --set val   # top-N mixing, measures recomputed (GPU, ~5 s/series)
python 4_model_selection/evaluate_combination.py --set test --from-val
python 4_model_selection/plot_selection_boxplots.py --families ConvNet=convnet_w32_sqrtw-lr1e-3 \
       ROCKET=rocket_w32_sqrtw-wd1e-2-k1000                   # boxplots -> figures/model_selection/
```

Measure and label names carry every parameter, defaults included (`3_metric_calculator/metrics/names.py`):
`VUS_PR-L64`, `NDCG-k5-w10`, `AVUSI-k5-w10-M50-L64`, `ADDC-k5-w10-L64`, `HARC-k5-w10-L64` (k = cutoff of NDCG@k,
w = DCM smoothing window, M = sensitivity levels, L = max buffer length of VUS-PR); figures show them as e.g.
`aVUSi@5 (w=10, M=50, L=64)`. Selectors end with their label: `convnet_w32_noval-sqrtw-lr1e-3_AVUSI-k5-w10-M50-L64`.

Two different k: the cutoff k of NDCG@k / aVUSi@k (5 or 1; `NDCG-k5-w10` vs `NDCG-k1-w10`, `--k` of
`plot_selection_boxplots.py`) and the number N of detectors mixed after selection (top-N mixing: the N detectors with
the highest mean probability, `average`, or vote share, `vote`). `evaluate_combination.py` calls N `--k` / column `k` /
`_k<N>` in file names (`<selector>__average_k3.csv` = top-3 mixing); figures label it `avg-top3` / `vote-top3`.

Selectors over a subset of 5 detectors (`common.DETECTOR_SUBSETS`: `d5` = AE, EncDec, HBOS, RBF, TranAD; `d5nd` =
CBLOF, COPOD, DAE, EncDec, OmniAnomaly, without the dominant TranAD/RBF/AE). Each figure is about one detector pool:
its base detectors, the AvgEns and the Oracle over the same detectors, its selectors and their top-N mixing.

```bash
python 4_model_selection/extract_train_subset.py --detectors auto_encoder encdec_ad hbos random_black_forest tran_ad
python 4_model_selection/train_deep.py --model convnet --window-size 32 --label AVUSI-k5-w10-M50-L64 --class-weights sqrt --lr 1e-3 \
       --tag d5-sqrtw-lr1e-3 --train-subset d5_AE-EncDec-HBOS-RBF-TranAD_eps0.01   # 5 classes
python 4_model_selection/evaluate_combination.py --set test --selectors avgens_d5 --weightings average --k 5  # AvgEns-5
python 2_anomaly_detector/build_avg_ens_scores.py --missing --name avg_ens_d5 \
       --detectors auto_encoder encdec_ad hbos random_black_forest tran_ad   # its S/DCM (gitignored, ~820 MB)
python 4_model_selection/extract_test_subset.py --subset d5                   # class-balanced test subsets
python 4_model_selection/plot_selection_boxplots.py --tag d5-sqrtw-lr1e-3 --subset d5 --no-static --horizontal \
       --weightings average [--panels VUS_PR-L64 NDCG-k5-w10] [--test-subset d5_ratio3_seed0 [--test-subset-label AVUSI-k5-w10-M50-L64]]
```

Labels from the paper's post-hoc combinations (`common.DERIVED_LABELS`): AddC@k / HarC@k = arithmetic / harmonic
mean of VUS-PR and NDCG@k per (series, detector), for k = 5 (`--label ADDC-k5-w10-L64 | HARC-k5-w10-L64`) and k = 1 (`--label ADDC-k1-w10-L64 | HARC-k1-w10-L64`).
They are selector labels only (columns `label_ADDC-*`, `label_HARC-*` of `split.csv`).

Measures at k = 1 (`common.EXTRA_MEASURES`): NDCG@1 (`NDCG-k1-w10`) and aVUSi@1 (`AVUSI-k1-w10-M50-L64`) are both
measures and selector labels. Paper series take them from `results/settings_six/results.csv`, the 417 non-paper series
from a recompute (GPU, about 40 min); `build_labels.py` merges them into `metrics.csv` and `split.csv`:

```bash
python 3_metric_calculator/recompute_metrics.py --dataset settings_six --grid k1 --series non-paper --gpu   # -> recomputed/k1-non-paper (gitignored)
python 4_model_selection/build_labels.py
python 4_model_selection/train_deep.py --model convnet --window-size 32 --label AVUSI-k1-w10-M50-L64 --class-weights sqrt --lr 1e-3 \
       --tag noval-sqrtw-lr1e-3 --train-subset d10_all_eps0_train-val
python 4_model_selection/evaluate_combination.py --set paper --selectors convnet_w32_noval-sqrtw-lr1e-3_AVUSI-k1-w10-M50-L64 \
       --k 3 --weightings average   # --set paper = the 973 training series (train + val)
python 4_model_selection/plot_selection_boxplots.py --tag noval-sqrtw-lr1e-3 --weightings average --no-static \
       --horizontal --set paper --k 1   # one figure per cutoff: --k 1 (VUS-PR, NDCG@1, aVUSi@1 and their
                                         # selectors, AddC@1, HarC@1) or --k 5 (the same at k = 5); file name _k<k>w10
                                         # (add --base-panels for the VUS-PR and NDCG@k panels only: _k<k>w10_base)
```

`evaluate_combination.py` adds a measure missing from a stored configuration by recomputing it from the stored
weights, without recomputing the other measures.

Selectors over all 10 detectors trained without a val set (`extract_train_subset.py --sets train val`: the train subset
pools the 195 val series in, `train_deep.py` then trains 30 epochs and keeps the last one, top-N mixing uses a fixed
N = 3):

```bash
python 4_model_selection/extract_train_subset.py --all-detectors --eps 0 --sets train val            # all 973 series
python 4_model_selection/extract_train_subset.py --all-detectors --eps 0 --sets train val --cap 60 --union
    # dominant classes capped at 60 series per label, union over the labels: one series set for every selector
python 4_model_selection/train_deep.py --model convnet --window-size 32 --label HARC-k5-w10-L64 --class-weights sqrt --lr 1e-3 \
       --tag noval-sqrtw-lr1e-3 --train-subset d10_all_eps0_train-val
python 4_model_selection/evaluate_combination.py --set test --selectors convnet_w32_noval-sqrtw-lr1e-3_HARC-k5-w10-L64 \
       --k 3 --weightings average
python 4_model_selection/extract_test_subset.py --subset d10
python 4_model_selection/plot_selection_boxplots.py --tag noval-sqrtw-lr1e-3 --weightings average --no-static \
       --horizontal [--test-subset d10_ratio3_seed0]
```

Pareto view on the two base measures (mean VUS-PR vs mean NDCG@k per selector, one panel per k and decision; Pareto
front, 95% bootstrap CIs, utopia point and relative distance to it): `python 4_model_selection/plot_selection_pareto.py --tag noval-sqrtw-lr1e-3 [--set paper]`
(`--tag d5-noval-sqrtw-lr1e-3 --subset d5 --ks 1` for the 5-detector pool) -> `pareto_<set>_<pool>_<selectors>_<decision>_w<w>`.

Pool `d7` (without TranAD, RBF, MTAD-GAT): selectors on the k = 1, w = 0 labels, trained on all 973 paper series,
then their avg-top3 mix and the AvgEns-7 on the test set, and explained precision at the top 1% of the timestamps
(EP@1% = precision x NDCG@k of the true positives; paired Wilcoxon of the aVUSi selector against AddC / HarC):

```bash
python 4_model_selection/extract_train_subset.py --detectors cblof auto_encoder copod denoising_auto_encoder encdec_ad \
       hbos omni_anomaly --eps 0 --sets train val
python 4_model_selection/train_deep.py --model convnet --window-size 32 --label AVUSI-k1-w0-M50-L64 --class-weights sqrt \
       --lr 1e-3 --tag d7-noval-sqrtw-lr1e-3 --train-subset d7_CBLOF-AE-COPOD-DAE-EncDec-HBOS-Omni_eps0_train-val
       # likewise VUS_PR-L64, NDCG-k1-w0, ADDC-k1-w0-L64, HARC-k1-w0-L64
python 4_model_selection/evaluate_selection.py --set test
python 4_model_selection/evaluate_combination.py --set test --k 3 --weightings average --no-smoothing 1 \
       --selectors convnet_w32_d7-noval-sqrtw-lr1e-3_{VUS_PR-L64,NDCG-k1-w0,AVUSI-k1-w0-M50-L64,ADDC-k1-w0-L64,HARC-k1-w0-L64}
python 4_model_selection/evaluate_combination.py --set test --selectors avgens_d7 --k 7 --weightings average --no-smoothing 1
python 4_model_selection/plot_selection_boxplots.py --tag d7-noval-sqrtw-lr1e-3 --subset d7 --weightings average \
       --no-static --horizontal --k 1 --w 0 [--base-panels]
       # with --base-panels --for-manuscript: Fig. of Sect. 6 of the manuscript, without title, in
       # figures/model_selection/manuscript/ and copied to aVUSi_overleaf/figures/model_selection/
       # (with --for-manuscript the selector names drop the w subscript)
python 4_model_selection/evaluate_explained_precision.py [--decision vote] [--q 0.01 0.05]
       # -> results/settings_six/model_selection/explained_precision/<set>_<pool>_<prefix>_<decision>_top3{,_summary,_tests}.csv
python 4_model_selection/make_selection_table.py      # Table of Sect. 6: the five d7 selectors (single and avg-top3), mean
       # VUS-PR, NDCG@1, EP@1%, its precision and NDCG of the true positives, Wilcoxon against MS-aVUSi@1
       # -> figures/model_selection/manuscript/table_selection_test_d7_k1w0.tex, copied to aVUSi_overleaf/tables/
```

Agreement between the selector labels (per series, the pool's detectors ranked by VUS-PR, NDCG@k, aVUSi@k, AddC@k,
HarC@k; mean Kendall's tau_b of two rankings, and the share of series with the same best detector; k = 1, w = 0 and
k = 5, w = 10, other pairs with `--kw 1,0 1,10`): `python 4_model_selection/plot_kendall_tau.py [--set paper] [--subset d5 | --all-detectors]` (default:
test set, pool d7) -> `kendall_tau_<set>_<pool>_k1w0_k5w10.{pdf,png,csv}`. `--avgens` also ranks the AvgEns of the
pool (as Fig. 7 of the paper; `..._with_avgens`, and `mean_rank_<set>_<pool>_with_avgens_k<k>w<w>.csv`). `--selectors convnet_w32_d7-noval-sqrtw-lr1e-3
[--decision vote] [--top-n 3]` also ranks the selectors (one detector and avg-topN mix, from `selection_per_series.csv`
and `combination/<set>/`) and the AvgEns of the pool (file name `..._with_<prefix>_<decision>_top<N>`), and writes the
mean rank of every algorithm per measure to `mean_rank_<set>_<pool>_with_..._k<k>w<w>.csv`.

Smoothing check: NDCG@k and aVUSi@k without DCM smoothing (w = 0: `NDCG-k5-w0`, `AVUSI-k5-w0-M50-L64`, k = 1 likewise)
of the AvgEns and the avg-top3 mixing of the selectors, next to the default w = 10 (paired boxes, Wilcoxon):

```bash
python 4_model_selection/evaluate_combination.py --set test --weightings average --k 3 --no-smoothing 5 \
       --selectors convnet_w32_noval-sqrtw-lr1e-3_{VUS_PR-L64,NDCG-k5-w10,AVUSI-k5-w10-M50-L64,ADDC-k5-w10-L64,HARC-k5-w10-L64}
python 4_model_selection/evaluate_combination.py --set test --selectors avgens_d10 --weightings average --k 10 --no-smoothing
python 4_model_selection/plot_smoothing_boxplots.py --tag noval-sqrtw-lr1e-3 --k 5   # -> boxplots_smoothing_<set>_<pool>_<selectors>_k<k>w10-w0
python 4_model_selection/plot_smoothing_boxplots.py --tag d5-noval-sqrtw-lr1e-3 --subset d5 --k 1
```

Selectors trained on the labels without DCM smoothing (`common.NOSMOOTH_LABELS` and `NOSMOOTH_DERIVED_LABELS`:
`NDCG-k<k>-w0`, `AVUSI-k<k>-w0-M50-L64`, `ADDC-k<k>-w0-L64`, `HARC-k<k>-w0-L64`, k = 5 and 1). In the figures a selector's name has the w of its label as a subscript: MS-aVUSi@5 with subscript 10
(default smoothing) or 0 (none); M and L, the same for every label, are given in the figure title.
The per-detector w = 0 values come from a CPU recompute (`--grid w0`, about 2 h for the 417 non-paper series and
6 h for the 973 paper series), which `build_labels.py` merges into `metrics.csv` and `split.csv`:

```bash
python 3_metric_calculator/recompute_metrics.py --dataset settings_six --grid w0 --series non-paper --n-jobs 14   # -> recomputed/w0-non-paper
python 3_metric_calculator/recompute_metrics.py --dataset settings_six --grid w0 --series paper --n-jobs 14       # -> recomputed/w0
python 4_model_selection/build_labels.py
python 4_model_selection/extract_train_subset.py --all-detectors --eps 0 --sets train val
python 4_model_selection/train_deep.py --model convnet --window-size 32 --label NDCG-k5-w0 --class-weights sqrt --lr 1e-3 \
       --tag noval-sqrtw-lr1e-3 --train-subset d10_all_eps0_train-val
python 4_model_selection/evaluate_selection.py --set test
python 4_model_selection/evaluate_combination.py --set test --weightings average --k 3 --no-smoothing 5 \
       --selectors convnet_w32_noval-sqrtw-lr1e-3_{NDCG-k5-w0,AVUSI-k5-w0-M50-L64,ADDC-k5-w0-L64,HARC-k5-w0-L64}
python 4_model_selection/plot_selection_boxplots.py --tag noval-sqrtw-lr1e-3 --weightings average --no-static \
       --horizontal --k 5 --w 0   # measures and selectors at w = 0; file name _k5w0
python 4_model_selection/plot_selection_boxplots.py --tag d7-noval-sqrtw-lr1e-3 --subset d7 --weightings average \
       --no-static --horizontal --k 1 --w 10 --label-w 0   # selectors trained on the w = 0 labels, panels at
                                                          # w = 10; file name _k1w10_labels-w0
python 4_model_selection/plot_selection_pareto.py --tag noval-sqrtw-lr1e-3 --w 0   # NDCG@k at w = 0 on the y axis,
                                                                                  # w = 0 selectors as triangles; _w0
```

Base detectors of a pool and the Oracle over it, one panel per measure (VUS-PR, NDCG@k, aVUSi@k, AddC@k, HarC@k), no
selectors: `python 4_model_selection/plot_detector_boxplots.py [--set paper] [--k 1] [--w 0] [--exclude ...]` (default
pool: without TranAD, RBF, MTAD-GAT) -> `boxplots_detectors_<set>_<pool>_k<k>w<w>`.

Sensitivity of the labels to k and w (grid k = 1..5, w = 0, 2, 4, 6, 8, 10; NDCG@k from
`3_metric_calculator/recompute_metrics.py --grid ndcg-kw --no-vus-pr [--series non-paper]`):

```bash
python 4_model_selection/build_ndcg_kw.py [--exclude ...]          # metrics_ndcg_kw.csv (VUS-PR, NDCG@k, AddC@k,
                                                                   # HarC@k per (k, w)) + label_distribution_<pool>_ndcg_kw.csv
python 4_model_selection/plot_ndcg_vs_k.py [--set test] [--exclude ...]          # mean NDCG@k vs k, per w and combined
python 4_model_selection/plot_label_change_vs_w.py [--set test] [--exclude ...]  # % series whose NDCG@k label changes with w
python 4_model_selection/plot_label_pies.py [--set test] [--exclude ...]         # label pies per measure and (k, w)
python 4_model_selection/plot_label_pies.py --manuscript                         # appendix figure: d7 on the train and test series,
       # five measures at k = 1, w = 0, no title; figures/model_selection/manuscript/, copied to aVUSi_overleaf/figures/model_selection/
```

`--exclude` without detectors uses all 10 (pool `d10`); the default pool is `d7` (without TranAD, RBF, MTAD-GAT).
aVUSi@k for the grid: `recompute_metrics.py --grid avusi-kw --no-vus-pr --gpu --skip-columns-of <results.csv ...>`
(only the combinations missing from those files); `plot_label_pies.py` leaves a (k, w) empty until it is complete.

Figure names: `boxplots_<set>_<pool>_<selectors>_<decision>[_with_ensembles]_k<k>w<w>[_base][_<panels>]`
`[_bal-<subset>[-<label>]][_horizontal]`, with `<pool>` = `d10` (all detectors), `d5` or `d5nd`; k and w (the cutoff and
the DCM smoothing window of the labels and panels) are always written, `k5w10` for figures made without `--k`. The
manuscript figure (`--manuscript`) keeps its fixed name `boxplots_test_convnet_selection_manuscript[_horizontal]`.

| Output | Tracked | Content |
|---|---|---|
| `results/settings_six/model_selection/split.csv` | yes | per series: `set` (train 778 / val 195 / test 417), `label_<name>` for the 17 label names of `common.SELECTOR_LABELS` (detector name), `_id` (class index in `common.DETECTORS`), `n_tied_*` |
| `results/settings_six/model_selection/metrics.csv` | yes | per (series, algorithm), 11 algorithms incl. AvgEns: `VUS_PR-L64`, `NDCG-k5-w10`, `AVUSI-k5-w10-M50-L64`, `NDCG-k1-w10`, `AVUSI-k1-w10-M50-L64` and the same four at w = 0 (`NDCG-k5-w0`, …) — the lookup table for evaluating selections |
| `results/settings_six/model_selection/baselines_{per_series,summary}.csv` | yes | val/test values of single detectors, best-on-train, AvgEns, random (expectation) and the per-measure oracles |
| `results/settings_six/model_selection/train_subsets/<name>/` | yes | labels among a detector subset per label metric (near-ties dropped, optionally undersampled), class counts |
| `results/settings_six/model_selection/test_subsets/<subset>_ratio<r>_seed<s>.csv` | yes | per label metric, the test series of a class-balanced subset (each class ≤ r × the smallest, random) |
| `results/settings_six/model_selection/combination/<set>/avgens_<subset>__average_k5.csv` | yes | measures of the AvgEns over a detector subset |
| `2_anomaly_detector/results/settings_six/merged_results/avg_ens_<subset>/` | no | S and DCM of that AvgEns (gzip), from `build_avg_ens_scores.py --detectors` |
| `4_model_selection/data/settings_six/windows_w<w>.npz` | no (366 MB for w = 32) | `X` (N, d, w) float32 z-normalised windows, `series_index`, `start`, `series` |

Labels: argmax over the 10 base detectors, ties to the first in `common.DETECTORS`. Split: train/val stratified on
the aVUSi label, seed 42, the same split for all three label metrics. Windows: each dimension z-normalised over the
series, non-overlapping windows covering the whole series (first window `X[:w]`, the rest from `T % w`).
