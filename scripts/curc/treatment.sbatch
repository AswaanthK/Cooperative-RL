#!/bin/bash
#SBATCH --job-name=cooprl-treatment
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --array=0-2
#SBATCH --output=cooprl-treatment-%A_%a.out
#SBATCH --no-requeue

set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the Cooperative-RL source directory}"
repo_dir=$PWD
base_config="$repo_dir/configs/mappo_8x8.yaml"
python_bin="${CURC_PYTHON:-$repo_dir/.venv/bin/python}"
threads="${SLURM_CPUS_PER_TASK:?Request CPUs with sbatch --cpus-per-task}"
seed="${SLURM_ARRAY_TASK_ID:?Submit as a three-seed job array}"
array_id="${SLURM_ARRAY_JOB_ID:?Submit as a three-seed job array}"
budget="${1:-200000}"
probe_every="${2:-10000}"

if [[ $# -gt 2 || ! "$budget" =~ ^[1-9][0-9]*$ || ! "$probe_every" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Usage: sbatch scripts/curc/treatment.sbatch [joint steps] [probe interval]\n' >&2
    exit 2
fi
if [[ "$python_bin" != /* || ! -x "$python_bin" || ! -f "$base_config" ]]; then
    printf 'Submit from the source root and set CURC_PYTHON to an absolute Python path.\n' >&2
    exit 2
fi

run_root="${CURC_RUN_ROOT:-/scratch/alpine/${USER:?}/Cooperative-RL/t45-treatment}"
if [[ "$run_root" != /* ]]; then
    printf 'CURC_RUN_ROOT must be an absolute path.\n' >&2
    exit 2
fi
job_dir="$run_root/$array_id"
name="treatment_s$seed"
run_dir="$job_dir/runs/$name"
mkdir -p -- "$job_dir/runs"
mkdir -- "$run_dir"

export PYTHONHASHSEED=0
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
run_python=(srun --ntasks=1 --cpus-per-task="$threads" --cpu-bind=cores --mem=0 --export=ALL "$python_bin" -u)
config="$run_dir/pilot-config.yaml"
"$python_bin" - "$base_config" "$config" "$probe_every" <<'PY'
from pathlib import Path
import sys
import yaml

base, target, interval = sys.argv[1:]
config = yaml.safe_load(Path(base).read_text())
config["probe_every"] = int(interval)
Path(target).write_text(yaml.safe_dump(config))
PY

if [[ -f "$repo_dir/source-revision.txt" ]]; then
    cp -- "$repo_dir/source-revision.txt" "$run_dir/source-revision.txt"
else
    git -C "$repo_dir" rev-parse --verify HEAD > "$run_dir/source-revision.txt"
fi
sha256sum -- "$config" "$repo_dir/scripts/curc/treatment.sbatch" > "$run_dir/input-sha256.txt"
printf 'TREATMENT_START seed=%s budget=%s probe_every=%s CPU_threads=%s\nResults: %s\n' \
    "$seed" "$budget" "$probe_every" "$threads" "$run_dir"

cd -- "$job_dir"
time "${run_python[@]}" -m mappo.train \
    --config "$config" --sampler teacher_fbc_staged --run-name "$name" --seed "$seed" \
    --total-steps "$budget" --threads "$threads"
time "${run_python[@]}" -m eval.run \
    --policy mappo --ckpt "$run_dir/checkpoint.pt" --worlds hard --seed 0 --episodes \
    --out "$run_dir/eval.json" > "$run_dir/evaluation.log"
printf 'TREATMENT_COMPLETE %s\n' "$name"
