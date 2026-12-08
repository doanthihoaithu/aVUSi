#!/usr/bin/env bash
# Copy detector scores (S and DCM) from the LNGS HPC cluster into 2_anomaly_detector/results/.
#
# Cluster layout (REMOTE_DIR) -> local layout (LOCAL_DIR):
#   settings_six/<sub>/<detector>/...            -> settings_six/<sub>/<detector>/...   (S, DCM, results.csv)
#   smd/..., asd/... (except per-series folders) -> smd/..., asd/...                     (every file: scores/,
#                                                    new_metrics/, manual_scenarios/, results.csv)
#   smd/machine-*/merged_results/<det>/<s>.csv/  -> smd/merged_results/<det>/<s>.csv/      (S, DCM)
#   asd/omi-*/merged_results/<det>/<s>.csv/      -> asd/merged_results/<det>/<s>.csv/      (S, DCM)
# On the cluster the SMD/ASD detector runs were made one series at a time, so their S/DCM sit in one
# folder per series; locally they are merged into <ds>/merged_results like settings_six.
#
# The cluster login uses a password, so the script opens CONNS SSH connections up front (one password
# prompt each) and every rsync reuses a free one (SSH ControlMaster). One connection carries ~0.5 MB/s
# however many rsyncs share it, so speed scales with CONNS. Datasets are queued in the order given;
# re-running skips files already copied.
#
# Usage (run on the local machine):
#   bash 2_anomaly_detector/fetch_scores_from_hpc.sh                  # asd, smd, then settings_six
#   bash 2_anomaly_detector/fetch_scores_from_hpc.sh smd asd          # only the given datasets
#   CONNS=6 bash 2_anomaly_detector/fetch_scores_from_hpc.sh          # parallel connections (default 4)
#   DRY_RUN=1 bash 2_anomaly_detector/fetch_scores_from_hpc.sh        # show what would be copied
#   ALL_FILES=1 bash 2_anomaly_detector/fetch_scores_from_hpc.sh      # copy every file, not only S/DCM
#   LIST=1 bash 2_anomaly_detector/fetch_scores_from_hpc.sh           # only list remote dataset folders
#   SKIP_ALGS= bash 2_anomaly_detector/fetch_scores_from_hpc.sh       # also copy the skipped algorithms
#   COMPRESS=1 bash 2_anomaly_detector/fetch_scores_from_hpc.sh asd   # gzip the fetched S/DCM afterwards
#
# Score files compressed locally with compress_scores.py (<file>.gz) are not downloaded again.
#
# SKIP_ALGS: algorithm folders not copied (space-separated). Default: the six SMD two-detector scenarios
# ({max,min,median,random}_acc_*_interp), which the manuscript does not use (deleted locally 2026-12-08).
set -euo pipefail

REMOTE_HOST="${REMOTE_HOST:-doan@login.hpc.lngs.infn.it}"
REMOTE_DIR="${REMOTE_DIR:-/home/doan/projects/MuMSAD_interpretability/2-TimeEval-docker/results}"
CONNS="${CONNS:-4}"
SKIP_ALGS="${SKIP_ALGS-max_acc_max_interp max_acc_min_interp min_acc_max_interp min_acc_min_interp median_acc_median_interp random_acc_random_interp}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_DIR="${LOCAL_DIR:-$SCRIPT_DIR/results}"
LOG_DIR="$LOCAL_DIR/.fetch_logs"

if [[ $# -gt 0 ]]; then
  DATASETS=("$@")
else
  DATASETS=(asd smd settings_six)
fi
[[ "${LIST:-0}" == "1" ]] && CONNS=1

# Per-series result folders inside <ds>/ on the cluster, for the real datasets.
declare -A SERIES_GLOB=([smd]='machine-*' [asd]='omi-*')

# Logging in separately per rsync fails: parallel password prompts collide in one terminal, and the
# keys the SSH agent offers first count as failed attempts ("Too many authentication failures").
# SSH_AUTH_OPTS can be overridden (e.g. SSH_AUTH_OPTS= once a key is installed on the cluster).
SSH_AUTH_OPTS="${SSH_AUTH_OPTS:--o PreferredAuthentications=keyboard-interactive,password}"
CTRL_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fetch_hpc.XXXXXX")"
cleanup() {
  local i
  for ((i = 0; i < CONNS; i++)); do
    ssh -o ControlPath="$CTRL_DIR/ctl$i" -O exit "$REMOTE_HOST" 2>/dev/null || true
  done
  rm -rf "$CTRL_DIR"
}
trap cleanup EXIT
for ((i = 0; i < CONNS; i++)); do
  echo "Opening connection $((i + 1))/$CONNS to $REMOTE_HOST (enter your cluster password)..."
  # shellcheck disable=SC2086
  ssh -f -N -M -o ControlPath="$CTRL_DIR/ctl$i" -o ControlPersist=yes $SSH_AUTH_OPTS "$REMOTE_HOST"
done

# ssh command over connection $1. BatchMode: if the connection is gone, fail instead of prompting.
ssh_over() { echo "ssh -o ControlPath=$CTRL_DIR/ctl$1 -o ControlMaster=no -o BatchMode=yes"; }

if [[ "${LIST:-0}" == "1" ]]; then
  $(ssh_over 0) "$REMOTE_HOST" "ls -d $REMOTE_DIR/*/ $REMOTE_DIR/*/*/"
  exit 0
fi

# Filter sets, by name: S_DCM keeps scores, DCM and results.csv; SERIES keeps S and DCM only (the
# per-series results.csv files would overwrite each other once merged); ALL keeps every file.
S_DCM=(--include='*/' --include='anomaly-scores.csv' --include='docker-algorithm-dimension-contribution.csv'
       --include='results.csv' --exclude='*')
SERIES=(--include='*/' --include='anomaly-scores.csv' --include='docker-algorithm-dimension-contribution.csv'
        --exclude='*')
ALL=()
if [[ "${ALL_FILES:-0}" == "1" ]]; then S_DCM=(); SERIES=(); fi
RSYNC_OPTS=(-azm)
[[ "${DRY_RUN:-0}" == "1" ]] && RSYNC_OPTS+=(-n -v)

# Copy one unit "<remote path>|<local path>|<filter set>" (paths relative to REMOTE_DIR / LOCAL_DIR)
# over the first free connection. Each connection has a lock file; xargs runs CONNS units at once.
copy_unit() {
  local src dst filt i rc log excl
  IFS='|' read -r src dst filt <<<"$1"
  local -n filters="$filt"
  log="$LOG_DIR/${src//\//__}.log"
  mkdir -p "$LOCAL_DIR/$dst"
  # Files already kept as <file>.gz locally (compress_scores.py): exclude <file> from the transfer.
  excl="$CTRL_DIR/exclude.$BASHPID"
  (cd "$LOCAL_DIR/$dst" && find . -name '*.gz' -printf '/%P\n' | sed 's/\.gz$//') >"$excl"
  while true; do
    for ((i = 0; i < CONNS; i++)); do
      rc=0
      flock -n -E 99 "$CTRL_DIR/lock$i" \
        rsync "${RSYNC_OPTS[@]}" -e "$(ssh_over "$i")" --exclude-from="$excl" "${filters[@]}" \
        "$REMOTE_HOST:$REMOTE_DIR/$src/" "$LOCAL_DIR/$dst/" >"$log" 2>&1 || rc=$?
      [[ $rc -eq 99 ]] && continue   # connection busy, try the next one
      if [[ $rc -eq 0 ]]; then
        echo "  done   $src"
      else
        echo "  FAILED $src (see $log)" >&2
      fi
      return "$rc"
    done
    sleep 1
  done
}
export -f copy_unit ssh_over
export LOCAL_DIR LOG_DIR REMOTE_HOST REMOTE_DIR CTRL_DIR CONNS
mkdir -p "$LOG_DIR"

remote() { $(ssh_over 0) "$REMOTE_HOST" "cd $REMOTE_DIR && $1"; }

# True if the unit folder <ds>/<sub>/<alg> is an algorithm listed in SKIP_ALGS.
skipped() { [[ " $SKIP_ALGS " == *" ${1##*/} "* ]]; }

failed=()
all_units=()
for ds in "${DATASETS[@]}"; do
  echo "=== $ds: $REMOTE_HOST:$REMOTE_DIR -> $LOCAL_DIR/$ds/"
  if [[ -n "${SERIES_GLOB[$ds]:-}" ]]; then
    # Real dataset: the whole <ds>/ folder (split by sub-folder), plus one unit per series folder.
    glob="${SERIES_GLOB[$ds]}"
    if ! subs=$(remote "find $ds -mindepth 2 -maxdepth 2 -type d -not -path '$ds/$glob/*' | sort") \
        || ! series=$(remote "ls -d $ds/$glob/merged_results | sort -V"); then
      echo "!!! Cannot list $ds on the cluster (check the folder name with LIST=1)" >&2
      failed+=("$ds"); continue
    fi
    mkdir -p "$LOCAL_DIR/$ds"
    rsync "${RSYNC_OPTS[@]}" -e "$(ssh_over 0)" --exclude='/*/*/' \
      "$REMOTE_HOST:$REMOTE_DIR/$ds/" "$LOCAL_DIR/$ds/" || failed+=("$ds (top level)")
    for s in $series; do all_units+=("$s|$ds/merged_results|SERIES"); done
    for u in $subs; do skipped "$u" && echo "  skip   $u" || all_units+=("$u|$u|ALL"); done
  else
    # Synthetic dataset: <ds>/<sub>/<detector> folders.
    if ! subs=$(remote "find $ds -mindepth 2 -maxdepth 2 -type d | sort"); then
      echo "!!! Cannot list $ds on the cluster (check the folder name with LIST=1)" >&2
      failed+=("$ds"); continue
    fi
    mkdir -p "$LOCAL_DIR/$ds"
    # Files sitting above the parallel units (depth 1-2), e.g. <ds>/new_metrics/results.csv.
    rsync "${RSYNC_OPTS[@]}" -e "$(ssh_over 0)" --exclude='/*/*/' "${S_DCM[@]}" \
      "$REMOTE_HOST:$REMOTE_DIR/$ds/" "$LOCAL_DIR/$ds/" || failed+=("$ds (top level)")
    for u in $subs; do skipped "$u" && echo "  skip   $u" || all_units+=("$u|$u|S_DCM"); done
  fi
done

# One queue over all datasets, in the order given, so the connections stay busy across datasets.
# bash -c re-reads the array options, so pass them through as a serialized string.
echo "=== Copying ${#all_units[@]} folders over $CONNS connections"
if [[ ${#all_units[@]} -gt 0 ]] && ! printf '%s\n' "${all_units[@]}" \
    | RSYNC_OPTS_STR="$(declare -p RSYNC_OPTS S_DCM SERIES ALL)" \
      xargs -P "$CONNS" -I{} bash -c 'eval "$RSYNC_OPTS_STR"; copy_unit "$1"' _ {}; then
  failed+=("some folders")
fi

if [[ "${COMPRESS:-0}" == "1" && "${DRY_RUN:-0}" != "1" ]]; then
  echo "=== Compressing the fetched score files"
  python3 "$SCRIPT_DIR/compress_scores.py" --results-dir "$LOCAL_DIR" "${DATASETS[@]}" || failed+=("compression")
fi

if [[ ${#failed[@]} -gt 0 ]]; then
  echo "Failed: ${failed[*]} -- re-run the script to retry (already copied files are skipped)" >&2
  exit 1
fi
echo "Done."
