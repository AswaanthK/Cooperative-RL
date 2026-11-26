# Self-imitation confirmation and multi-layout transfer

## Methods

**Self-imitation.** The Alpine CPU array `36375055` extends standard self-imitation (`demo_sil`, coefficient 0.1) from seeds 200–204 to 200–209. Each new run starts from its archived faster-scout imitation actor, uses the existing demonstration loss and optimizer settings, and trains for 1M student rollout steps. The original five self-imitation runs and their anchored PPO controls ran on Windows. The five additional self-imitation runs use two CPU threads with PyTorch 2.15.0 on Alpine. The comparison matches training seeds and rollout budgets. Self-imitation adds optimizer updates.

**Transfer.** Alpine array `36375056` fits fresh actors on faster-scout demonstrations from four training placements for 36 epochs, using equal action weights. All 1,080 training worlds use the original training start groups, and each placement contributes 270 worlds. The final epoch initializes anchored PPO with standard self-imitation. The anchor reuses the same four-placement demonstration bank, and the student samples rollouts uniformly over those placements. All five runs use seeds 200–204 and the same 1M rollout budget. The comparison includes the starting multi-layout actor, the earlier uniform-layout PPO condition, and Teacher D. The two earlier PPO controls start from nominal-only imitation, and Teacher D charges its probes to the training budget.

Each checkpoint is scored from tick zero. The nominal and shifted suites use the [publication split](../publication-study/manifest.json) and three fixed action draws per world. The [transfer protocol](transfer-protocol.json) defines an additional panel of six held-out kit/patient placements, including the shifted layout. The placement analysis first averages within each training seed and then across seeds. The training and evaluation start groups are disjoint, and every tested placement has 144 feasible rescue witnesses and 72 infeasible salvage witnesses. Paired 95% percentile intervals resample training seeds.

## Results

### Ten-seed self-imitation comparison

| Layout | Method | Rescue | Mean mobile salvage | Worst-seed salvage | Return |
|---|---|---:|---:|---:|---:|
| Nominal | Anchored PPO | 70.30% | 99.44% | 98.61% | 34.72 |
| Nominal | Anchored PPO + SIL | 70.14% | 99.40% | 97.84% | 35.04 |
| Shifted | Anchored PPO | 12.11% | 72.16% | 68.21% | 15.54 |
| Shifted | Anchored PPO + SIL | 15.32% | 70.73% | 68.06% | 16.97 |

The ten-seed nominal SIL effect was −0.16 percentage points of rescue (95% CI −1.81 to +1.81) and +0.32 return (−0.52 to +1.24). Both intervals span zero. The initial five-seed return gain of +1.35 narrowed after including the additional seeds. On the shifted layout, SIL's paired rescue gain was +3.22 points (−3.52 to +10.74), and every seed missed 95% salvage. [Per-seed results and intervals](summary.md)

### Multi-layout transfer

| Policy, seeds 200–204 | Nominal rescue | Shifted rescue | Shifted salvage | Rescue across six unseen placements | Salvage across six unseen placements |
|---|---:|---:|---:|---:|---:|
| Uniform layout PPO | 6.02% | 0.88% | 94.01% | 0.15% | 98.91% |
| Teacher D | 8.43% | 0.14% | 95.00% | 0.03% | 98.34% |
| Multi-layout imitation | 66.85% | 10.51% | 94.38% | 3.15% | 96.99% |
| Multi-layout anchored PPO + SIL | 68.24% | 21.67% | 99.60% | 5.49% | 98.66% |

On the shifted layout, fine-tuning raised rescue by 11.16 points over the multi-layout starting actor (95% CI +5.32 to +16.99). All five seeds reached at least 98.61% salvage. Gate B rescue reached 43.15% and Gate A rescue was 0.19%.

Across six unseen placements, the combined method improved rescue by 5.35 points over uniform layout PPO (+3.52 to +7.09) and by 5.46 over Teacher D (+3.64 to +7.06). Mean return was 24.59 versus 29.04 for both controls. Rescue was concentrated on the shifted and lower-kit layouts. Seed 204 reached 93.98% salvage on the upper-kit layout, the only seed–placement failure of the 95% target across the six unseen placements. The pilot measures the combined multi-layout initialization and fine-tuning recipe. [Placement details and paired intervals](summary.md)

## Archive

All ten Alpine runs exited successfully. The five new self-imitation runs took 17:30–18:06 each and the transfer runs took 20:00–20:56 each, including evaluation. The evidence bundle contains the 15 checkpoint files, training logs, exact configs, scores, source overlay, and SHA-256 checksums. Independent CPU scoring reproduced both publication suites exactly for the archived self-imitation seed 205 and transfer seed 200. [CURC archive](https://ondemand.rc.colorado.edu/pun/sys/dashboard/files/fs/projects/depa9289/Cooperative-RL/pilots/exp4-followup-306e42d) · [Verified run index](curc-followup-index.json)

## Figures

- **Figure 2. Rescue by training seed.** The horizontal offsets show four policies evaluated from the same seed's starting actor and held-out worlds. [PDF](figures/figure-2-rescue-by-seed.pdf) · [PNG](figures/figure-2-rescue-by-seed.png)
- **Figure 3. Rescue and salvage.** Each mark represents a method mean or a scripted rule's score. The dashed line marks 95% salvage. The hard-suite panel uses a separate x-axis scale and shows the earlier T49 comparison, feasible-only MAPPO, and the tuned, refined, one-decision, and retained curricula. [PDF](figures/figure-3-rescue-and-salvage.pdf) · [PNG](figures/figure-3-rescue-and-salvage.png)
- **Figure 4. Layout transfer.** Faint points represent individual training seeds and solid marks represent means. The nominal and shifted columns use all available scores. The six-placement SIL mean uses seeds 205–209 and the other six-placement means use seeds 200–204. The paired transfer comparisons use the matched 200–204 seeds. [PDF](figures/figure-4-layout-transfer.pdf) · [PNG](figures/figure-4-layout-transfer.png)

## Reproduce

Run from the repository root with the CPU setup in [README.md](../../README.md#setup). Figure generation uses Matplotlib.

```sh
PYTHONHASHSEED=0 python -m scripts.exp4_followup sil 205 --out /path/to/sil-s205 --threads 2
PYTHONHASHSEED=0 python -m scripts.exp4_followup transfer 200 --out /path/to/transfer-s200 --threads 2
python -m scripts.exp4 report --out docs/exp4-overnight
python -m analysis.exp4_figures
```

The first two commands create a new results directory for each seed. Its `receipt.json` records the checkpoint, config, and score hashes and separates the student rollouts and probe costs. To update the tables, copy the seed's score JSON into `docs/exp4-overnight` before running `report` and rebuilding the figures.
