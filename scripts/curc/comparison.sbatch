#!/bin/bash
#SBATCH --job-name=cooprl-comparison
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --array=0-19%5
#SBATCH --output=cooprl-comparison-%A_%a.out
#SBATCH --no-requeue

set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the comparison source directory}"
plan="${1:?Pass the path to the prepared experiment plan}"
python_bin="${CURC_PYTHON:-$PWD/.venv/bin/python}"
run_root="${CURC_RUN_ROOT:-/scratch/alpine/${USER:?}/Cooperative-RL/t49}"
array_id="${SLURM_ARRAY_JOB_ID:?Submit this script as an array}"
task="${SLURM_ARRAY_TASK_ID:?Submit this script as an array}"
threads="${SLURM_CPUS_PER_TASK:?Request CPUs with sbatch --cpus-per-task}"
if [[ $# -ne 1 || ! -f "$plan" || "$run_root" != /* || "$python_bin" != /* || ! -x "$python_bin" ]]; then
    printf 'Pass one prepared plan and set absolute CURC_RUN_ROOT and CURC_PYTHON paths.\n' >&2
    exit 2
fi

export PYTHONHASHSEED=0 OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
srun --ntasks=1 --cpus-per-task="$threads" --cpu-bind=cores --mem=0 --export=ALL \
    "$python_bin" -u -m scripts.comparison run "$plan" "$run_root/$array_id" "$task"
