# T42 return-progress teacher

`--sampler teacher_p` samples tick-zero training scenarios using teacher D's fixed feasible/infeasible probe pairs and timing contexts. The training stratum mix remains the configured feasible/infeasible probability.

For each context the probe's physical mean team return is normalized to [0, 1] using bounds [-40, 50]. These bounds cover the hard 60-tick environment. The teacher passes one minus that normalized return to the existing priority table. The table measures positive decreases in its EMA loss, mixes uniform and priority sampling, and caps each bin's probability. Raw returns, normalized returns, loss, EMA, progress, and probability are logged. Returns outside the bounds are clipped for priority scoring.

The normalization bounds are an implementation choice for this pilot. On the current hard configuration there are two timing bins. The shared probability cap relaxes to one half for each bin, giving equal sampling probabilities. A richer context configuration is needed for adaptive priorities to change the distribution. This limitation applies to teacher D's timing bins as well and should be stated in the T49 comparison.

```bash
python -m mappo.train --sampler teacher_p --run-name p_s0 --seed 0 --total-steps 200000 --threads 4
```

Fixed probes consume joint steps, are charged to the training budget, preserve the trainer's RNG state, and never update policy weights. Evaluation uses the standard tick-zero harness. Unit tests verify increased priority after improving return, clipping, invalid-input handling, matching probe worlds, and end-to-end training with correct step accounting.
