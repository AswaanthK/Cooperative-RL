#!/bin/bash
#SBATCH --job-name=cooprl-publication
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=cooprl-publication-%A_%a.out
#SBATCH --no-requeue

set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the study source directory}"
manifest="${1:?Pass the absolute path to the frozen manifest}"
batch="${2:?Pass core, long, pilot, faster, or rules}"
python_bin="${CURC_PYTHON:-$PWD/.venv/bin/python}"
task="${SLURM_ARRAY_TASK_ID:?Submit this script as an array}"
threads="${SLURM_CPUS_PER_TASK:?Request CPUs with sbatch --cpus-per-task}"
if [[ $# -ne 2 || "$manifest" != /* || ! -f "$manifest" || "$python_bin" != /* || ! -x "$python_bin" ]]; then
    printf 'Pass an absolute manifest path and a batch. Set an absolute CURC_PYTHON path.\n' >&2
    exit 2
fi

export PYTHONHASHSEED=0 OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
srun --ntasks=1 --cpus-per-task="$threads" --cpu-bind=cores --mem=0 --export=ALL \
    "$python_bin" -u -m scripts.publication_study run "$manifest" "$batch" "$task" --threads "$threads"
