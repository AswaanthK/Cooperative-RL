# T42 return-progress teacher

`--sampler teacher_p` samples tick-zero training scenarios using teacher D's fixed feasible/infeasible probe pairs and timing contexts. The training stratum mix remains the configured feasible/infeasible probability.

For each context the probe's physical mean team return is normalized to [0, 1] using bounds [-40, 50]. These bounds cover the hard 60-tick environment. The teacher passes one minus that normalized return to the existing priority table. The table measures positive decreases in its EMA loss, mixes uniform and priority sampling, and caps each bin's probability. Raw returns, normalized returns, loss, EMA, progress, and probability are logged. Returns outside the bounds are clipped for priority scoring.

The normalization bounds are an implementation choice for this pilot. On the current hard configuration there are two timing bins. The original probability cap relaxes to one half for each bin, giving equal sampling probabilities. Adaptive priorities can change the distribution with a larger configured cap or richer contexts. The original default also applies to teacher D's timing bins.

The sampling cap is now configurable through the Python constructor or named sampler options in YAML. The retention pilot uses a cap of 0.8 to allow different weights across the two timing bins. Controlled tests verify that increasing one bin's return increases its sampling probability. The configured cap is logged as `teacher_sampling_cap`.

```yaml
sampler_options:
  teacher_p:
    sampling_cap: 0.8
```

```bash
python -m mappo.train --sampler teacher_p --run-name p_s0 --seed 0 --total-steps 200000 --threads 4
```

Fixed probes consume joint steps, are charged to the training budget, preserve the trainer's RNG state, and never update policy weights. Evaluation uses the standard tick-zero harness. Unit tests verify increased priority after improving return, clipping, invalid-input handling, matching probe worlds, and end-to-end training with correct step accounting.

## CURC validation

CPU arrays `36150959` and `36150984` completed seeds 0–2 successfully. The first exercised training and hard-world evaluation at a 12,000-step budget. The second used a 6,000-step budget and a 1,000-step probe interval to exercise teacher updates. Every final checkpoint evaluated all 90 hard worlds. Each probe run recorded a positive probe cost, and the charged total equaled rollout steps plus probe steps.

The source revision was `5900cd292d8f738a5c1896d1641cc1d2cad3a036`. Both arrays' runs, source bundle, validation summary, and Slurm accounting are archived at `/projects/depa9289/Cooperative-RL/pilots/t45-refined/archives/t42-smoke`, with verified checksums. These short runs validate the training and evaluation pipeline.
