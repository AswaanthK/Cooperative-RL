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
  The imitation arms use the final epoch of a fixed 36-epoch fit. Validation
  probes are charged and repeated epochs reuse the demonstration data.
- The faster scout collects the kit while staging both rescuers west of the
  gates. Both can see the two gates from their posts. Firsthand evidence of
  the seal event triggers treatment through the open route or retreat after a
  two-gate closure. Both teachers use public map and role setup. The oracle's
  hidden schedule is used for witness and timing analysis.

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
