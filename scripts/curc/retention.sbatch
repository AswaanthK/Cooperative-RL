#!/bin/bash
#SBATCH --job-name=cooprl-retention
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --array=0-8
#SBATCH --output=cooprl-retention-%A_%a.out
#SBATCH --no-requeue

set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the source directory}"
repo_dir=$PWD
python_bin="${CURC_PYTHON:-$repo_dir/.venv/bin/python}"
threads="${SLURM_CPUS_PER_TASK:?Request CPUs with sbatch --cpus-per-task}"
task="${SLURM_ARRAY_TASK_ID:?Submit as an array}"
array_id="${SLURM_ARRAY_JOB_ID:?Submit as an array}"
budget="${1:-200000}"
probe_every="${2:-2500}"
mode="${3:-pilot}"

if [[ $# -gt 3 || ! "$budget" =~ ^[1-9][0-9]*$ || ! "$probe_every" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Usage: sbatch scripts/curc/retention.sbatch [steps] [probe interval] [pilot|p-smoke]\n' >&2
    exit 2
fi
case "$mode" in
    pilot)
        case "$task" in
            0|1|2) sampler=teacher_fbc_refined; condition=refined ;;
            3|4|5) sampler=teacher_fbc_onestep; condition=onestep ;;
            6|7|8) sampler=teacher_fbc_retained; condition=retained ;;
            *) exit 2 ;;
        esac
        seed=$((task % 3))
        ;;
    p-smoke)
        [[ "$task" =~ ^[0-2]$ ]] || exit 2
        sampler=teacher_p
        condition=p_adaptive
        seed=$task
        ;;
    *) exit 2 ;;
esac

run_root="${CURC_RUN_ROOT:-/scratch/alpine/${USER:?}/Cooperative-RL/t45-retention}"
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
"$python_bin" - "$repo_dir/configs/mappo_8x8.yaml" "$config" "$probe_every" <<'PY'
from pathlib import Path
import sys
import yaml

base, target, interval = sys.argv[1:]
config = yaml.safe_load(Path(base).read_text())
config["probe_every"] = int(interval)
config["probe_context_rng"] = True
config["sampler_options"] = {
    "teacher_fbc_refined": {"probes_per_context": 4},
    "teacher_fbc_onestep": {"probes_per_context": 4},
    "teacher_fbc_retained": {"probes_per_context": 4},
    "teacher_p": {"sampling_cap": 0.8},
}
Path(target).write_text(yaml.safe_dump(config))
PY
if [[ -f "$repo_dir/source-revision.txt" ]]; then
    cp -- "$repo_dir/source-revision.txt" "$run_dir/source-revision.txt"
else
    git -C "$repo_dir" rev-parse HEAD > "$run_dir/source-revision.txt"
fi
sha256sum -- "$config" "$repo_dir/scripts/curc/retention.sbatch" > "$run_dir/input-sha256.txt"
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
run_python=(srun --ntasks=1 --cpus-per-task="$threads" --cpu-bind=cores --mem=0 --export=ALL "$python_bin" -u)
printf 'RETENTION_START mode=%s sampler=%s seed=%s steps=%s\n' "$mode" "$sampler" "$seed" "$budget"
cd -- "$job_dir"
time "${run_python[@]}" -m mappo.train --config "$config" --sampler "$sampler" \
    --run-name "$name" --seed "$seed" --total-steps "$budget" --threads "$threads"
time "${run_python[@]}" -m eval.run --policy mappo --ckpt "$run_dir/checkpoint.pt" \
    --worlds hard --seed 0 --episodes --out "$run_dir/eval.json" > "$run_dir/evaluation.log"
time "${run_python[@]}" -m eval.trajectory --policy mappo --ckpt "$run_dir/checkpoint.pt" \
    --worlds hard --seed 0 --label "$name-final" --out "$run_dir/final.jsonl"
"${run_python[@]}" -m eval.trajectory --replay "$run_dir/final.jsonl"
if [[ "$mode" == pilot ]]; then
    "${run_python[@]}" -m analysis.checkpoint_probes "$run_dir/checkpoint.pt" \
        --out "$run_dir/final-probes.json" --threads "$threads"
fi
if [[ -f "$run_dir/best_checkpoint.pt" ]]; then
    time "${run_python[@]}" -m eval.run --policy mappo --ckpt "$run_dir/best_checkpoint.pt" \
        --worlds hard --seed 0 --episodes --out "$run_dir/eval_best.json" > "$run_dir/evaluation-best.log"
    time "${run_python[@]}" -m eval.trajectory --policy mappo --ckpt "$run_dir/best_checkpoint.pt" \
        --worlds hard --seed 0 --label "$name-best" --out "$run_dir/best.jsonl"
    "${run_python[@]}" -m eval.trajectory --replay "$run_dir/best.jsonl"
    "${run_python[@]}" -m analysis.checkpoint_probes "$run_dir/best_checkpoint.pt" \
        --out "$run_dir/best-probes.json" --threads "$threads"
fi
printf 'RETENTION_COMPLETE %s\n' "$name"
