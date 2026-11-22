#!/bin/bash
#SBATCH --job-name=cooprl-refined
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --array=0-5
#SBATCH --output=cooprl-refined-%A_%a.out
#SBATCH --no-requeue

set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the source directory}"
repo_dir=$PWD
python_bin="${CURC_PYTHON:-$repo_dir/.venv/bin/python}"
threads="${SLURM_CPUS_PER_TASK:?Request CPUs with sbatch --cpus-per-task}"
task="${SLURM_ARRAY_TASK_ID:?Submit as an array}"
array_id="${SLURM_ARRAY_JOB_ID:?Submit as an array}"
budget="${1:-200000}"
probe_every="${2:-10000}"
mode="${3:-matched}"

if [[ $# -gt 3 || ! "$budget" =~ ^[1-9][0-9]*$ || ! "$probe_every" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Usage: sbatch scripts/curc/refined.sbatch [steps] [probe interval] [matched|sweep|confirm]\n' >&2
    exit 2
fi
sampler=teacher_fbc_refined
case "$mode" in
    matched)
        case "$task" in
            0|1|2) sampler=teacher_fbc_staged; condition=staged ;;
            3|4|5) condition=refined ;;
            *) exit 2 ;;
        esac
        seed=$((task % 3))
        ;;
    sweep)
        [[ "$task" =~ ^[0-3]$ ]] || exit 2
        condition="sweep$task"
        seed=0
        ;;
    confirm)
        [[ "$task" =~ ^[0-2]$ ]] || exit 2
        condition=refined_tuned
        seed=$task
        ;;
    *) exit 2 ;;
esac

run_root="${CURC_RUN_ROOT:-/scratch/alpine/${USER:?}/Cooperative-RL/t45-refined}"
if [[ "$run_root" != /* || "$python_bin" != /* || ! -x "$python_bin" ]]; then
    printf 'Set absolute paths for CURC_RUN_ROOT and CURC_PYTHON.\n' >&2
    exit 2
fi
job_dir="$run_root/$array_id"
name="${condition}_s$seed"
run_dir="$job_dir/runs/$name"
mkdir -p -- "$job_dir/runs"
mkdir -- "$run_dir"
config="$run_dir/pilot-config.yaml"
"$python_bin" - "$repo_dir/configs/mappo_8x8.yaml" "$config" "$probe_every" "$mode" "$task" <<'PY'
import os
from pathlib import Path
import sys
import yaml

base, target, interval, mode, task = sys.argv[1:]
config = yaml.safe_load(Path(base).read_text())
config["probe_every"] = int(interval)
if mode == "sweep":
    config["lr"] = (0.0001, 0.0003)[int(task) // 2]
    config["entropy_coef"] = (0.01, 0.03)[int(task) % 2]
if mode == "confirm":
    config["lr"] = float(os.environ["CURC_LR"])
    config["entropy_coef"] = float(os.environ["CURC_ENTROPY"])
Path(target).write_text(yaml.safe_dump(config))
PY
cp -- "$repo_dir/source-revision.txt" "$run_dir/source-revision.txt"
sha256sum -- "$config" "$repo_dir/scripts/curc/refined.sbatch" > "$run_dir/input-sha256.txt"
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
run_python=(srun --ntasks=1 --cpus-per-task="$threads" --cpu-bind=cores --mem=0 --export=ALL "$python_bin" -u)
printf 'REFINED_START mode=%s sampler=%s seed=%s steps=%s\n' "$mode" "$sampler" "$seed" "$budget"
cd -- "$job_dir"
time "${run_python[@]}" -m mappo.train --config "$config" --sampler "$sampler" \
    --run-name "$name" --seed "$seed" --total-steps "$budget" --threads "$threads"
time "${run_python[@]}" -m eval.run --policy mappo --ckpt "$run_dir/checkpoint.pt" \
    --worlds hard --seed 0 --episodes --out "$run_dir/eval.json" > "$run_dir/evaluation.log"
printf 'REFINED_COMPLETE %s\n' "$name"
