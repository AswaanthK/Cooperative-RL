# Held-out cooperative rescue study

The study follows the [T49 comparison](../t49-t50/README.md). It tests whether
earlier gate confirmation and treatment help a recurrent actor rescue from tick
zero on held-out start groups. Training keeps the fixed simulator reward and
uses the ordinary recurrent actor observations.

## Frozen protocol

- The permutation-independent start split uses seed `20261123` and holds out
  four validation and six test groups from ten training groups. The same
  held-out assignments and seal outcomes appear on the original map and on
  the shifted map with kit `(4,1)` and patient `(3,6)`.
- Each test suite contains 216 worlds, with 72 matched assignments and
  timings and three seal outcomes. Learned policies use action draws 0, 1,
  and 2 per world. Individual draws stay within each training seed's estimate.
- The five confirmation conditions use seeds 200–209. Pilot seeds 100–102
  compare the two demonstration teachers on validation worlds. Uniform MAPPO
  seeds 200–202 also run to 2,000,000 interactions at the same settings.
- The requested confirmation limit is 200,000 expert, rollout, and probe
  interactions per run. PPO finishes its final rollout and any due probe.
  Its nominal draws use one-third infeasible worlds, matching the
  demonstration mix before Teacher P reweights seal timings.
  The imitation arms use the final epoch of a fixed 36-epoch fit. Validation
  probes are charged and repeated epochs reuse the demonstration data.
- The faster scout collects the kit while staging both rescuers west of the
  gates. Both can see the two gates from their posts. Firsthand evidence of
  the seal event triggers treatment through the open route or retreat after a
  two-gate closure. Both teachers use public map and role setup. The oracle's
  hidden schedule is used for witness and timing analysis.

## Outcome definitions

Feasible rescue completion requires the patient and all three mobile agents
to reach shelter. Infeasible mobile salvage is the share of mobile agents
who reach shelter in two-gate closures. The tables also report deaths,
evidence-supported infeasibility reports, unsupported claims, and team return.

The milestone plot uses all feasible episodes at each stage. Treatment
positions require two active agents on distinct cells adjacent to the patient,
one with the kit. Treatment starts at the first successful joint treatment
tick. The carry audit checks whether the actual carried patient's cell and
start tick admit a time-aware path to shelter at the two-tick carry cadence.
The planner's reachable window is recorded separately from what the policy
did on the rest of that trajectory.

We average the matched worlds and action draws within each training seed,
then use 10,000 percentile bootstrap draws of the seed means. Paired
comparisons first subtract results within each seed. These intervals
quantify training-seed variation on the two fixed evaluation suites.

## Confirmation results

All 59 training jobs and five rule evaluations completed on Alpine. The
[per-seed tables](publication-results.md) cover 73,440 evaluation episodes
and 366 verified replay examples. The [matched cases](replay-cases.md)
show the learned and scripted timing on two Gate A trials.

| Policy | Nominal rescue | Nominal infeasible salvage | Shifted rescue | Shifted infeasible salvage |
|---|---:|---:|---:|---:|
| Uniform MAPPO | 0.00% | 100.00% | 0.00% | 100.00% |
| Teacher P | 0.00% | 100.00% | 0.00% | 100.00% |
| Original scout imitation | 23.03% | 98.72% | 1.23% | 94.18% |
| Imitation without direct treatment-action supervision | 0.00% | 98.87% | 0.00% | 93.41% |
| Faster-scout imitation | 70.30% | 99.07% | 8.77% | 69.23% |
| Faster scout rule | 75.00% | 100.00% | 75.00% | 100.00% |

On the nominal map, the faster-scout actor rescued 978 of 2,160 Gate A
patients and 2,059 of 2,160 Gate B patients. Original imitation rescued
zero and 995, respectively. The paired Gate A gain was 45.28 percentage
points (95% CI 44.07 to 46.30). Every faster-scout seed passed the 95%
infeasible salvage threshold.

On the shifted map the faster-scout actor rescued zero Gate A patients and
379 of 2,160 Gate B patients. Relative to original imitation, infeasible
salvage fell 24.95 points (paired 95% CI −27.89 to −21.30). Its weakest
seed reached 67.44%. The T50 feasible-rescue margin cleared on both maps.
The joint Gate A and salvage improvement criterion passed on the nominal
map and failed on the shifted map. The faster scout rule recalculated
routes with the shifted public blueprint and retained its performance.

A breakdown by seal time locates the remaining nominal timing limit. All
978 Gate A rescues occurred after a tick-12 seal. After a tick-16 seal,
the faster policy entered carry in 1,038 of 1,080 nominal Gate A trials.
None of those starts admitted a safe path to shelter. Across both timings,
the nominal faster policy entered the safe carry window in 1,021 of 2,160
Gate A trials. On the shifted map that fell to 28 of 2,160.

The validation pilot rescued 52, 59, and 62 of 144 Gate A patients with
faster-scout imitation, with 95.83%, 98.84%, and 98.61% infeasible salvage.
Original imitation rescued zero Gate A patients in each validation seed.

The long uniform MAPPO controls stopped at 2,000,082, 2,000,033, and
2,000,132 joint steps on seeds 200–202. Each completed zero feasible
rescues and salvaged all mobile agents in infeasible worlds on both suites.
The additional training reproduced the short runs' evacuation outcomes.

The [rescue and salvage figure](figures/rescue-salvage.pdf) shows the
marginal 95% seed intervals and the 95% salvage target. The
[milestone figure](figures/rescue-milestones.pdf) shows the fraction of
feasible episodes reaching each stage, separated by map and sealed gate.

## Execution

From the pinned source checkout, prepare a manifest in a new study directory.
The preparation step replays each declared oracle witness.

```bash
PYTHONHASHSEED=0 python -m scripts.publication_study prepare "$study/manifest.json"
```

Use the same manifest and pinned source in every array. Submit from the
source directory with `CURC_PYTHON` set to the project's CPU interpreter.
Batch indices identify fixed conditions and seeds independently of job IDs.

| Batch | Indices | Outputs |
|---|---:|---|
| `core` | 0–39 | Uniform MAPPO, Teacher P, original scout imitation, and treatment-action ablation |
| `long` | 0–2 | 2M-step uniform MAPPO controls |
| `pilot` | 0–5 | Matched validation pilots |
| `faster` | 0–9 | Faster-scout imitation confirmation |
| `rules` | 0–4 | Always evacuate, fixed retreat, both scout rules, and the privileged oracle |

```bash
sbatch --account=ucb-general --array=0-39%10 \
  --export=ALL,CURC_PYTHON="$curc_python" \
  scripts/curc/publication.sbatch "$study/manifest.json" core
python -m analysis.publication_report "$study" --out "$report_dir"
```

A successful slot writes per-episode results, checked trajectory examples,
and a receipt that hashes its training and evaluation files. Failed attempts
retain their logs under `attempts/`. A retry uses the same array index with
the frozen source and manifest. The analysis verifies the complete matrix and
generates the paired intervals and plots. Install Matplotlib for figure
export or select `--tables-only` on a cluster environment.

## Reproducibility archive

The [frozen manifest](manifest.json) gives the exact source revision
`00341d0155af69b92abadf364140ac039579ab35`. The
[archive index](archive-index.json) records the five study arrays, the
smoke array, all Slurm exits, and the verified SHA-256 values.

The persistent archive contains 709 study checkpoint files, source,
configs, machine-readable results, and the trajectory examples.
Use `runs.tar.gz` for the complete study with training artifacts.
Use `publication-review-00341d0.tar.gz` for the per-episode scores, report,
configs, and replay examples. [CURC archive](https://ondemand.rc.colorado.edu/pun/sys/dashboard/files/fs/projects/depa9289/Cooperative-RL/pilots/publication-study/study-00341d0/archive)

Verify the downloaded files with `sha256sum -c SHA256SUMS`. Extract
`source-and-manifests.tar.gz` and `runs.tar.gz` into separate directories.
Run the report command from the extracted source and pass the directory
with the extracted `manifest.json` and `jobs/`. The per-seed headline
values were also recomputed independently from the saved scores. The
[machine-readable report](publication-results.json) contains the seed
estimates, paired contrasts, milestone counts, and guardrail decisions.
