#!/bin/bash
#SBATCH --job-name=cooprl-exp4
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=02:30:00
#SBATCH --output=cooprl-exp4-%A_%a.out
#SBATCH --no-requeue

set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the experiment source directory}"
mode="${1:?Pass sil or transfer}"
archive="${2:?Pass an absolute results directory}"
seed="${SLURM_ARRAY_TASK_ID:?Use the training seeds as the array indices}"
threads="${SLURM_CPUS_PER_TASK:?Request CPUs for PyTorch}"
python_bin="${CURC_PYTHON:?Set the absolute path to the project CPU Python}"
if [[ $# -ne 2 || "$archive" != /* || "$python_bin" != /* || ! -x "$python_bin" ]]; then
    printf 'Pass a mode and an absolute results directory. Set a runnable CURC_PYTHON.\n' >&2
    exit 2
fi
export PYTHONHASHSEED=0 OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
srun --ntasks=1 --cpus-per-task="$threads" --cpu-bind=cores --mem=0 --export=ALL \
    "$python_bin" -u -m scripts.exp4_followup "$mode" "$seed" --threads "$threads" \
    --out "$archive/$SLURM_ARRAY_JOB_ID/$mode-s$seed"
