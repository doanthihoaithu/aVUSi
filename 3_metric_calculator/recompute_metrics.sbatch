#!/bin/bash
# Slurm job: recompute VUS-PR, NDCG@k and aVUSi on the LNGS cluster with recompute_metrics.py.
# Prepare the inputs first (once): bash 2_anomaly_detector/prepare_cluster_layout.sh
#
# Submit from the repository root:
#   sbatch 3_metric_calculator/recompute_metrics.sbatch settings_six reference     # full k/w/M grid (Figs. 8, 9)
#   sbatch 3_metric_calculator/recompute_metrics.sbatch smd default
#   sbatch --cpus-per-task=32 --time=12:00:00 3_metric_calculator/recompute_metrics.sbatch settings_six reference
# Arguments: <dataset> [<grid: default|reference>] [extra recompute_metrics.py options].
# CPU only: on 2026-12-08 several workers sharing one GPU gave wrong values (see recompute_metrics.py --gpu).
# The run is resumable: if the job hits its time limit, submit it again and it continues where it stopped.
# Afterwards: python 3_metric_calculator/compare_recomputed_results.py --dataset <dataset> --grid <grid>
#
# Adjust the partition / account lines to the cluster (sinfo lists the partitions).
#SBATCH --job-name=avusi-recompute
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.log
##SBATCH --partition=<partition>
##SBATCH --account=<account>
set -euo pipefail

DATASET="${1:?usage: sbatch recompute_metrics.sbatch <dataset> [default|reference] [options]}"
GRID="${2:-default}"
shift $(( $# >= 2 ? 2 : 1 ))

# Python environment with numpy, pandas, torch, omegaconf: set PYTHON, or activate the env here, e.g.
#   source ~/miniconda3/etc/profile.d/conda.sh && conda activate <env>
PYTHON="${PYTHON:-python}"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # one thread per worker process
echo "$(date '+%F %T') host $(hostname), ${SLURM_CPUS_PER_TASK:-?} CPUs, dataset $DATASET, grid $GRID"
"$PYTHON" 3_metric_calculator/recompute_metrics.py --dataset "$DATASET" --grid "$GRID" \
    --n-jobs "${SLURM_CPUS_PER_TASK:-4}" "$@"
echo "$(date '+%F %T') done"
