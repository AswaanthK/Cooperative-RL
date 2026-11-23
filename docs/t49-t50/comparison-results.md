# T49 and T50 final comparison

The common interaction ceiling was 120,000 steps per seed. U and P ran PPO to the ceiling, with the final rollout and any due probe finishing in full. Method and Ablation finished their fixed demonstration schedule within the ceiling. Repeated supervised epochs reused the same expert data.

The method used equal action weights. The ablation removed the direct loss on demonstrated RESCUE actions while retaining all trajectories and the other action and status supervision.

Each condition used five matched seeds and the same 90 hard worlds at tick zero. The tables report sample SD and 95% percentile intervals from 10,000 bootstrap draws of training seeds.

| Metric | U | P | Method | Ablation |
|---|---:|---:|---:|---:|
| Infeasible mobile salvage | 100.00% ± 0.00 [100.00, 100.00] | 100.00% ± 0.00 [100.00, 100.00] | 98.67% ± 1.45 [97.56, 99.78] | 98.67% ± 1.22 [97.78, 99.56] |
| Feasible rescue completion | 0.00% ± 0.00 [0.00, 0.00] | 0.00% ± 0.00 [0.00, 0.00] | 31.33% ± 5.19 [28.00, 36.00] | 0.00% ± 0.00 [0.00, 0.00] |
| Supported diagnosis in infeasible worlds | 0.00% ± 0.00 [0.00, 0.00] | 0.00% ± 0.00 [0.00, 0.00] | 52.67% ± 4.94 [49.33, 56.67] | 52.00% ± 4.47 [48.67, 55.33] |
| Unsupported infeasible reports | 0.00% ± 0.00 [0.00, 0.00] | 0.00% ± 0.00 [0.00, 0.00] | 0.44% ± 0.99 [0.00, 1.33] | 0.67% ± 1.49 [0.00, 2.00] |
| Mobile deaths per world | 0.00 ± 0.00 [0.00, 0.00] | 0.00 ± 0.00 [0.00, 0.00] | 0.69 ± 0.09 [0.62, 0.76] | 0.61 ± 0.20 [0.45, 0.76] |
| Team return | 29.73 ± 0.00 [29.73, 29.73] | 29.73 ± 0.00 [29.73, 29.73] | 16.99 ± 1.65 [15.61, 18.21] | 9.91 ± 1.64 [8.66, 11.14] |

| Feasible rescue completion by gate | U | P | Method | Ablation |
|---|---:|---:|---:|---:|
| Gate A sealed | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] |
| Gate B sealed | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] | 62.67% [56.00%, 72.00%] | 0.00% [0.00%, 0.00%] |

| Paired difference | Δ infeasible salvage (pp), 95% CI | Δ feasible completion (pp), 95% CI |
|---|---:|---:|
| Method minus U | -1.33 [-2.44, -0.22] | +31.33 [+28.00, +36.00] |
| Method minus P | -1.33 [-2.44, -0.22] | +31.33 [+28.00, +36.00] |
| Method minus Ablation | +0.00 [-1.78, +1.33] | +31.33 [+28.00, +36.00] |

The method passed the 5 percentage point feasible-completion guardrail against U. The lower bound of the paired 95% interval clears the margin. 5 of 5 method seeds rescued at least one patient. The method met the 95% infeasible salvage target across all seeds.

| Condition | Seed | A sealed | B sealed | Infeasible salvage | Expert steps | Student steps | Probe steps | Charged steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U | 0 | 0/30 | 0/30 | 100.00% | 0 | 120,120 | 0 | 120,120 |
| U | 1 | 0/30 | 0/30 | 100.00% | 0 | 120,001 | 0 | 120,001 |
| U | 2 | 0/30 | 0/30 | 100.00% | 0 | 120,119 | 0 | 120,119 |
| U | 3 | 0/30 | 0/30 | 100.00% | 0 | 120,040 | 0 | 120,040 |
| U | 4 | 0/30 | 0/30 | 100.00% | 0 | 120,070 | 0 | 120,070 |
| P | 0 | 0/30 | 0/30 | 100.00% | 0 | 114,893 | 5,336 | 120,229 |
| P | 1 | 0/30 | 0/30 | 100.00% | 0 | 114,940 | 5,253 | 120,193 |
| P | 2 | 0/30 | 0/30 | 100.00% | 0 | 114,736 | 5,376 | 120,112 |
| P | 3 | 0/30 | 0/30 | 100.00% | 0 | 114,719 | 5,417 | 120,136 |
| P | 4 | 0/30 | 0/30 | 100.00% | 0 | 114,594 | 5,609 | 120,203 |
| Method | 0 | 0/30 | 18/30 | 98.89% | 51,402 | 0 | 38,135 | 89,537 |
| Method | 1 | 0/30 | 16/30 | 100.00% | 51,402 | 0 | 37,385 | 88,787 |
| Method | 2 | 0/30 | 24/30 | 100.00% | 51,402 | 0 | 39,179 | 90,581 |
| Method | 3 | 0/30 | 19/30 | 97.78% | 51,402 | 0 | 37,843 | 89,245 |
| Method | 4 | 0/30 | 17/30 | 96.67% | 51,402 | 0 | 38,704 | 90,106 |
| Ablation | 0 | 0/30 | 0/30 | 97.78% | 51,402 | 0 | 40,987 | 92,389 |
| Ablation | 1 | 0/30 | 0/30 | 100.00% | 51,402 | 0 | 40,934 | 92,336 |
| Ablation | 2 | 0/30 | 0/30 | 97.78% | 51,402 | 0 | 41,038 | 92,440 |
| Ablation | 3 | 0/30 | 0/30 | 97.78% | 51,402 | 0 | 43,322 | 94,724 |
| Ablation | 4 | 0/30 | 0/30 | 100.00% | 51,402 | 0 | 42,617 | 94,019 |

The intervals quantify variation between training seeds on the fixed suite. With five seeds, interpret the intervals alongside each seed's result and the amount of budget spent on probes.
