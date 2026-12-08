#!/usr/bin/env bash
# Copy the detector input data (X, L and DL per test series) from the LNGS HPC cluster into
# 2_anomaly_detector/data/mts/, the folder Module 2 and Module 3 read (data_folder in the configs).
# Needed to recompute VUS-PR / NDCG@k / aVUSi from the scores fetched by fetch_scores_from_hpc.sh.
#
#   cluster: $REMOTE_DIR/<dataset>/...   ->   local: 2_anomaly_detector/data/mts/<dataset>/...
#
# The cluster login uses a password, so the script opens CONNS SSH connections up front (one password
# prompt each) and reuses them (SSH ControlMaster). The data sit as many files in a few folders, so the
# file list is split into CONNS parts of about equal size, one rsync per connection.
# Files missing locally or with a different size than on the cluster are fetched (a size mismatch means a
# truncated or broken local copy); files with the same size are kept. OVERWRITE=1 fetches every file again.
# At the end the local files are checked against the cluster list.
# Files matching EXCLUDE (space-separated globs on the path relative to REMOTE_DIR) are skipped. The default
# skips exact duplicates of settings_six/semisupervised/: the CSVs in settings_six/unsupervised/ and zip
# archives (see RECOMPUTE_AND_STORAGE_PLAN.md, A1–A3). EXCLUDE= fetches everything.
#
# Usage (run on the local machine):
#   bash 2_anomaly_detector/fetch_data_from_hpc.sh                     # every dataset folder on the cluster
#   bash 2_anomaly_detector/fetch_data_from_hpc.sh smd asd             # only the given datasets
#   CONNS=6 bash 2_anomaly_detector/fetch_data_from_hpc.sh             # parallel connections (default 4)
#   DRY_RUN=1 bash 2_anomaly_detector/fetch_data_from_hpc.sh           # list and size only, copy nothing
#   OVERWRITE=1 bash 2_anomaly_detector/fetch_data_from_hpc.sh         # fetch every file again
#   EXCLUDE= bash 2_anomaly_detector/fetch_data_from_hpc.sh            # do not skip the duplicates
set -euo pipefail

REMOTE_HOST="${REMOTE_HOST:-doan@login.hpc.lngs.infn.it}"
REMOTE_DIR="${REMOTE_DIR:-/home/doan/projects/MuMSAD_interpretability/2-TimeEval-docker/data/mts}"
CONNS="${CONNS:-4}"
EXCLUDE="${EXCLUDE-settings_six/unsupervised/*.csv *.zip}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_DIR="${LOCAL_DIR:-$SCRIPT_DIR/data/mts}"
LOG_DIR="$LOCAL_DIR/.fetch_logs"
[[ "${DRY_RUN:-0}" == "1" ]] && CONNS=1

# Logging in separately per rsync fails: parallel password prompts collide in one terminal, and the
# keys the SSH agent offers first count as failed attempts ("Too many authentication failures").
SSH_AUTH_OPTS="${SSH_AUTH_OPTS:--o PreferredAuthentications=keyboard-interactive,password}"
CTRL_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fetch_hpc_data.XXXXXX")"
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

if [[ $# -gt 0 ]]; then
  DATASETS=("$@")
else
  mapfile -t DATASETS < <($(ssh_over 0) "$REMOTE_HOST" "cd $REMOTE_DIR && ls -d */ | tr -d /")
fi
echo "Datasets: ${DATASETS[*]}"

# Remote file list "<size> <path relative to REMOTE_DIR>" for the requested datasets.
REMOTE_LIST="$CTRL_DIR/remote.txt"
: >"$REMOTE_LIST"
for ds in "${DATASETS[@]}"; do
  if ! $(ssh_over 0) "$REMOTE_HOST" "cd $REMOTE_DIR && find $ds -type f -printf '%s %p\n'" >>"$REMOTE_LIST"; then
    echo "!!! Cannot list $ds on the cluster (folders: ssh $REMOTE_HOST ls $REMOTE_DIR)" >&2
    exit 1
  fi
done
if [[ -n "$EXCLUDE" ]]; then
  read -ra exclude_globs <<<"$EXCLUDE"
  kept="$CTRL_DIR/kept.txt"; skipped=0
  while read -r size path; do
    for g in "${exclude_globs[@]}"; do
      # shellcheck disable=SC2053  # $g is a glob on purpose
      [[ $path == $g ]] && { skipped=$((skipped + 1)); continue 2; }
    done
    echo "$size $path"
  done <"$REMOTE_LIST" >"$kept"
  mv "$kept" "$REMOTE_LIST"
  echo "Skipped $skipped files matching EXCLUDE ($EXCLUDE)"
fi
for ds in "${DATASETS[@]}"; do
  awk -v ds="$ds" 'index($2, ds "/") == 1 {n++; s += $1} END {printf "  %-14s %6d files  %7.2f GB\n", ds, n, s / 1e9}' "$REMOTE_LIST"
done
[[ "${DRY_RUN:-0}" == "1" ]] && { echo "DRY_RUN: nothing copied."; exit 0; }

# Files still to copy: all of them with OVERWRITE=1, else the ones missing locally or with another size.
TODO_LIST="$CTRL_DIR/todo.txt"
while read -r size path; do
  if [[ "${OVERWRITE:-0}" == "1" || ! -f "$LOCAL_DIR/$path" || $(stat -c %s "$LOCAL_DIR/$path") != "$size" ]]; then
    echo "$size $path"
  fi
done <"$REMOTE_LIST" >"$TODO_LIST"
total=$(wc -l <"$TODO_LIST")
echo "To copy: $total files ($(awk '{s += $1} END {printf "%.2f GB", s / 1e9}' "$TODO_LIST"))"

if [[ $total -gt 0 ]]; then
  # Split into CONNS lists of about equal size: largest file first, each to the lightest list.
  sort -rn "$TODO_LIST" | awk -v n="$CONNS" -v dir="$CTRL_DIR" '
    { b = 0; for (i = 1; i < n; i++) if (load[i] < load[b]) b = i
      load[b] += $1; print $2 > (dir "/part" b ".txt") }'
  mkdir -p "$LOG_DIR" "$LOCAL_DIR"
  # --ignore-times: the listed files are copied even when rsync's size+mtime check would skip them.
  RSYNC_OPTS=(-az --partial-dir=.rsync-partial --ignore-times)
  pids=()
  for ((i = 0; i < CONNS; i++)); do
    [[ -s "$CTRL_DIR/part$i.txt" ]] || continue
    echo "  connection $((i + 1)): $(wc -l <"$CTRL_DIR/part$i.txt") files"
    rsync "${RSYNC_OPTS[@]}" -e "$(ssh_over "$i")" --files-from="$CTRL_DIR/part$i.txt" \
      "$REMOTE_HOST:$REMOTE_DIR/" "$LOCAL_DIR/" >"$LOG_DIR/part$i.log" 2>&1 &
    pids+=("$i:$!")
  done
  for p in "${pids[@]}"; do
    if wait "${p#*:}"; then echo "  done   connection $((${p%%:*} + 1))"
    else echo "  FAILED connection $((${p%%:*} + 1)) (see $LOG_DIR/part${p%%:*}.log)" >&2; fi
  done
fi

# Check: every cluster file exists locally with the same size.
missing=0; differ=0
while read -r size path; do
  if [[ ! -f "$LOCAL_DIR/$path" ]]; then missing=$((missing + 1))
  elif [[ $(stat -c %s "$LOCAL_DIR/$path") != "$size" ]]; then differ=$((differ + 1)); echo "  size differs: $path" >&2
  fi
done <"$REMOTE_LIST"
echo "Check: $(wc -l <"$REMOTE_LIST") files on the cluster, $missing missing locally, $differ with a different size."
if [[ $missing -gt 0 || $differ -gt 0 ]]; then
  echo "Re-run the script to fetch the missing or differing files." >&2
  exit 1
fi
echo "Done."
