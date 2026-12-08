#!/usr/bin/env bash
# On the LNGS cluster: make the detector scores and datasets of the TimeEval runs visible inside this repo,
# in the layout the local machine has, so 3_metric_calculator/recompute_metrics.py runs with the default config.
#
# Nothing is copied and nothing in the source folders is changed: the script only creates symbolic links
#   2_anomaly_detector/data/mts/<ds>                                -> $SRC_DATA/<ds>
#   2_anomaly_detector/results/settings_six/merged_results/<det>    -> $SRC_RESULTS/settings_six/merged_results/<det>
#   2_anomaly_detector/results/<ds>/merged_results/<det>/<s>.csv    -> $SRC_RESULTS/<ds>/<s>/merged_results/<det>/<s>.csv
#                                                                      (smd: <s> = machine-*, asd: <s> = omi-*)
#   2_anomaly_detector/results/<ds>/scores/<alg>                    -> $SRC_RESULTS/<ds>/scores/<alg>   (AvgEns)
# On the cluster the SMD/ASD detectors were run one series at a time, so their S/DCM sit in one folder per series;
# the links merge them into <ds>/merged_results like settings_six. Recomputed metrics are then written to
# 2_anomaly_detector/results/<ds>/recomputed/ (gitignored), not into the TimeEval results.
#
# Usage, from anywhere (cheap, fine on the login node):
#   bash 2_anomaly_detector/prepare_cluster_layout.sh                 # settings_six, smd, asd
#   bash 2_anomaly_detector/prepare_cluster_layout.sh smd asd         # only these datasets
#   DRY_RUN=1 bash 2_anomaly_detector/prepare_cluster_layout.sh       # show what would be linked
# Re-running is safe: existing links are refreshed; a real file or folder in the way is left alone and reported.
# Then submit the recompute with 3_metric_calculator/recompute_metrics.sbatch.
set -euo pipefail

SRC_ROOT="${SRC_ROOT:-/home/doan/projects/MuMSAD_interpretability/2-TimeEval-docker}"
SRC_RESULTS="${SRC_RESULTS:-$SRC_ROOT/results}"
SRC_DATA="${SRC_DATA:-$SRC_ROOT/data/mts}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
DEST_RESULTS="${DEST_RESULTS:-$SCRIPT_DIR/results}"
DEST_DATA="${DEST_DATA:-$SCRIPT_DIR/data/mts}"
# Algorithm folders not linked (the six SMD two-detector scenarios, unused in the manuscript).
SKIP_ALGS="${SKIP_ALGS-max_acc_max_interp max_acc_min_interp min_acc_max_interp min_acc_min_interp median_acc_median_interp random_acc_random_interp}"

if [[ $# -gt 0 ]]; then DATASETS=("$@"); else DATASETS=(settings_six smd asd); fi
declare -A SERIES_GLOB=([smd]='machine-*' [asd]='omi-*')

linked=0 kept=0 blocked=0
skipped() { [[ " $SKIP_ALGS " == *" $1 "* ]]; }

# link <target> <link path>: create or refresh a symbolic link, never replacing a real file or folder.
link() {
  local target="$1" path="$2"
  if [[ -e "$path" && ! -L "$path" ]]; then
    echo "  in the way (not a link, left alone): $path" >&2
    blocked=$((blocked + 1)); return
  fi
  if [[ -L "$path" && "$(readlink "$path")" == "$target" ]]; then
    kept=$((kept + 1)); return
  fi
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "  would link $path -> $target"
  else
    mkdir -p "$(dirname "$path")"
    ln -sfn "$target" "$path"
  fi
  linked=$((linked + 1))
}

shopt -s nullglob
for ds in "${DATASETS[@]}"; do
  echo "=== $ds"
  [[ -d "$SRC_RESULTS/$ds" ]] || { echo "!!! no $SRC_RESULTS/$ds" >&2; exit 1; }

  # Dataset (X, L, DL): one link to the whole folder.
  if [[ -d "$SRC_DATA/$ds" ]]; then
    link "$SRC_DATA/$ds" "$DEST_DATA/$ds"
  else
    echo "  no data folder $SRC_DATA/$ds (labels needed for the recompute)" >&2
  fi

  if [[ -z "${SERIES_GLOB[$ds]:-}" ]]; then
    # Synthetic: the cluster already has <ds>/merged_results/<det>/<s>.csv/; link each detector folder.
    for d in "$SRC_RESULTS/$ds/merged_results"/*/; do
      det=$(basename "$d"); skipped "$det" && continue
      link "${d%/}" "$DEST_RESULTS/$ds/merged_results/$det"
    done
  else
    # SMD/ASD: link every <det>/<s>.csv folder of every series folder into one merged_results.
    n_series=0
    for sdir in "$SRC_RESULTS/$ds"/${SERIES_GLOB[$ds]}/merged_results; do
      n_series=$((n_series + 1))
      for d in "$sdir"/*/*.csv; do
        det=$(basename "$(dirname "$d")"); skipped "$det" && continue
        link "$d" "$DEST_RESULTS/$ds/merged_results/$det/$(basename "$d")"
      done
    done
    echo "  $n_series series folders"
  fi
  # Scores outside merged_results (AvgEns on SMD/ASD).
  for d in "$SRC_RESULTS/$ds/scores"/*/; do
    alg=$(basename "$d"); skipped "$alg" && continue
    link "${d%/}" "$DEST_RESULTS/$ds/scores/$alg"
  done

  # Summary: series per algorithm as the recompute will see them.
  if [[ "${DRY_RUN:-0}" != "1" ]]; then
    for d in "$DEST_RESULTS/$ds/merged_results"/*/; do        # one <s>.csv folder per series
      printf '  %-28s %5d series\n' "$(basename "$d")" "$(find -L "$d" -mindepth 1 -maxdepth 1 -type d -name '*.csv' | wc -l)"
    done
    for d in "$DEST_RESULTS/$ds/scores"/*/; do                # <s>.csv[.gz] + DCM per series
      printf '  %-28s %5d series\n' "$(basename "$d")" "$(ls -1 "$d" | grep -cE '\.csv(\.gz)?$' || true)"
    done
  fi
done

[[ -f "$REPO_DIR/conf/config.yaml" ]] || { [[ "${DRY_RUN:-0}" == "1" ]] || cp "$REPO_DIR/conf/config.yaml.example" "$REPO_DIR/conf/config.yaml"; echo "created conf/config.yaml from the example"; }
echo "Links: $linked new/updated, $kept unchanged, $blocked blocked"
[[ $blocked -eq 0 ]]
