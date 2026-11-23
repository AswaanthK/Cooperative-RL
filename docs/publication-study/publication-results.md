# Held-out cooperative rescue results

Verified **64/64 jobs** against manifest `a9aa45b0cc8f27d8cbc13eb91878922db2ac8e4e756a4f9a5010108fb205ee2c`. They contain 73,440 evaluation episodes and 366 verified replay examples.

Rates average evaluation worlds and action draws within each training seed. Brackets show 95% percentile intervals from 10,000 bootstrap draws of training seeds. Rule baselines are deterministic and have no seed interval. Rates in aggregate tables are percentages, and paired changes in rates are percentage points.

Safe carry window rates use all feasible episodes as the denominator. Conditional rates use episodes with a carry, leaving seeds with zero carries out of that estimate.

## Nominal test suite

| Condition | Seeds | Feasible rescue | Gate A sealed | Gate B sealed | Infeasible mobile salvage | Feasible arrivals in safe carry window | Safe window among carries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform MAPPO | 10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 100.00 [100.00, 100.00] | 0.00 [0.00, 0.00] | — |
| Teacher P | 10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 100.00 [100.00, 100.00] | 0.00 [0.00, 0.00] | — |
| Scout imitation | 10 | 23.03 [21.62, 24.63] | 0.00 [0.00, 0.00] | 46.06 [43.15, 49.26] | 98.72 [98.10, 99.29] | 27.22 [24.47, 30.07] | 46.11 [43.33, 48.89] |
| Imitation without treatment labels | 10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 98.87 [98.50, 99.23] | 0.00 [0.00, 0.00] | — |
| Faster scout imitation | 10 | 70.30 [68.73, 71.64] | 45.28 [44.12, 46.30] | 95.32 [93.33, 97.04] | 99.07 [98.72, 99.34] | 71.67 [70.14, 72.89] | 74.33 [74.10, 74.55] |
| Always evacuate | Rule | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | — |
| Fixed-time retreat | Rule | 50.00 | 50.00 | 50.00 | 58.33 | 50.00 | 100.00 |
| Scout rule | Rule | 41.67 | 0.00 | 83.33 | 100.00 | 41.67 | 45.45 |
| Faster scout rule | Rule | 75.00 | 50.00 | 100.00 | 100.00 | 75.00 | 75.00 |
| Privileged oracle | Rule | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Uniform MAPPO (2M) | 3 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 100.00 [100.00, 100.00] | 0.00 [0.00, 0.00] | — |

| Condition | Supported infeasibility diagnosis | Unsupported infeasibility claims | Feasible mobile deaths per episode | Infeasible mobile deaths per episode | Mean return |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform MAPPO | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 29.72 [29.72, 29.72] |
| Teacher P | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 29.72 [29.72, 29.72] |
| Scout imitation | 65.83 [63.98, 67.59] | 0.68 [0.34, 1.08] | 1.17 [1.12, 1.21] | 0.04 [0.02, 0.06] | 13.82 [13.14, 14.54] |
| Imitation without treatment labels | 65.00 [62.87, 67.13] | 0.25 [0.06, 0.46] | 0.90 [0.73, 1.07] | 0.03 [0.02, 0.04] | 9.56 [8.16, 10.86] |
| Faster scout imitation | 58.33 [57.55, 59.07] | 0.32 [0.11, 0.63] | 0.29 [0.28, 0.30] | 0.00 [0.00, 0.00] | 33.34 [32.89, 33.76] |
| Always evacuate | 0.00 | 0.00 | 0.00 | 0.00 | 29.72 |
| Fixed-time retreat | 0.00 | 0.00 | 0.00 | 0.00 | 30.70 |
| Scout rule | 100.00 | 0.00 | 1.08 | 0.00 | 18.52 |
| Faster scout rule | 100.00 | 0.00 | 0.25 | 0.00 | 34.98 |
| Privileged oracle | 0.00 | 0.00 | 0.00 | 0.00 | 42.12 |
| Uniform MAPPO (2M) | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 29.72 [29.72, 29.72] |

| Paired comparison | Seeds | Feasible rescue | Gate A sealed | Gate B sealed | Infeasible salvage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Teacher P − Uniform MAPPO | 10 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Scout imitation − Uniform MAPPO | 10 | +23.03 [+21.57, +24.65] | +0.00 [+0.00, +0.00] | +46.06 [+43.24, +49.26] | -1.28 [-1.91, -0.71] |
| Imitation without treatment labels − Uniform MAPPO | 10 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -1.13 [-1.50, -0.77] |
| Faster scout imitation − Uniform MAPPO | 10 | +70.30 [+68.77, +71.62] | +45.28 [+44.12, +46.30] | +95.32 [+93.33, +97.04] | -0.93 [-1.28, -0.66] |
| Faster scout imitation − Scout imitation | 10 | +47.27 [+44.65, +49.35] | +45.28 [+44.07, +46.30] | +49.26 [+45.05, +52.92] | +0.35 [-0.05, +0.82] |
| Scout imitation − Imitation without treatment labels | 10 | +23.03 [+21.57, +24.65] | +0.00 [+0.00, +0.00] | +46.06 [+43.15, +49.21] | -0.15 [-0.86, +0.46] |
| Uniform MAPPO (2M) − Uniform MAPPO (200k) | 3 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

The T50 rescue guardrail allows a 5-point feasible rescue drop relative to uniform MAPPO.

| Policy | Point estimate meets margin | Lower confidence bound meets margin |
| --- | --- | --- |
| Teacher P | Pass | Pass |
| Scout imitation | Pass | Pass |
| Imitation without treatment labels | Pass | Pass |
| Faster scout imitation | Pass | Pass |

**Faster scout improvement criterion** — Pass. Minimum infeasible salvage across faster scout seeds was 97.69%.

| Requirement | Outcome |
| --- | --- |
| Gate A gain of at least 15 points | Pass |
| Positive lower confidence bound for Gate A gain | Pass |
| At least 95% infeasible salvage per seed | Pass |
| At most a 5-point Gate B drop | Pass |

### Per-seed outcomes and interaction counts

| Condition | Seed | Gate A rescues | Gate B rescues | Infeasible mobile salvage | Expert | Student | Probe | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform MAPPO | 200 | 0/216 | 0/216 | 100.00% | 0 | 200,085 | 0 | 200,085 |
| Uniform MAPPO | 201 | 0/216 | 0/216 | 100.00% | 0 | 200,106 | 0 | 200,106 |
| Uniform MAPPO | 202 | 0/216 | 0/216 | 100.00% | 0 | 200,019 | 0 | 200,019 |
| Uniform MAPPO | 203 | 0/216 | 0/216 | 100.00% | 0 | 200,130 | 0 | 200,130 |
| Uniform MAPPO | 204 | 0/216 | 0/216 | 100.00% | 0 | 200,136 | 0 | 200,136 |
| Uniform MAPPO | 205 | 0/216 | 0/216 | 100.00% | 0 | 200,107 | 0 | 200,107 |
| Uniform MAPPO | 206 | 0/216 | 0/216 | 100.00% | 0 | 200,065 | 0 | 200,065 |
| Uniform MAPPO | 207 | 0/216 | 0/216 | 100.00% | 0 | 200,151 | 0 | 200,151 |
| Uniform MAPPO | 208 | 0/216 | 0/216 | 100.00% | 0 | 200,111 | 0 | 200,111 |
| Uniform MAPPO | 209 | 0/216 | 0/216 | 100.00% | 0 | 200,146 | 0 | 200,146 |
| Teacher P | 200 | 0/216 | 0/216 | 100.00% | 0 | 193,128 | 7,007 | 200,135 |
| Teacher P | 201 | 0/216 | 0/216 | 100.00% | 0 | 193,010 | 7,090 | 200,100 |
| Teacher P | 202 | 0/216 | 0/216 | 100.00% | 0 | 193,251 | 6,941 | 200,192 |
| Teacher P | 203 | 0/216 | 0/216 | 100.00% | 0 | 193,354 | 6,792 | 200,146 |
| Teacher P | 204 | 0/216 | 0/216 | 100.00% | 0 | 193,027 | 7,100 | 200,127 |
| Teacher P | 205 | 0/216 | 0/216 | 100.00% | 0 | 193,187 | 6,950 | 200,137 |
| Teacher P | 206 | 0/216 | 0/216 | 100.00% | 0 | 193,101 | 7,073 | 200,174 |
| Teacher P | 207 | 0/216 | 0/216 | 100.00% | 0 | 193,068 | 7,061 | 200,129 |
| Teacher P | 208 | 0/216 | 0/216 | 100.00% | 0 | 192,926 | 7,254 | 200,180 |
| Teacher P | 209 | 0/216 | 0/216 | 100.00% | 0 | 193,020 | 7,196 | 200,216 |
| Scout imitation | 200 | 0/216 | 99/216 | 97.07% | 42,492 | 0 | 50,772 | 93,264 |
| Scout imitation | 201 | 0/216 | 88/216 | 97.07% | 42,492 | 0 | 50,840 | 93,332 |
| Scout imitation | 202 | 0/216 | 92/216 | 98.15% | 42,492 | 0 | 51,721 | 94,213 |
| Scout imitation | 203 | 0/216 | 90/216 | 98.61% | 42,492 | 0 | 50,466 | 92,958 |
| Scout imitation | 204 | 0/216 | 113/216 | 100.00% | 42,492 | 0 | 51,067 | 93,559 |
| Scout imitation | 205 | 0/216 | 117/216 | 99.23% | 42,492 | 0 | 50,656 | 93,148 |
| Scout imitation | 206 | 0/216 | 90/216 | 99.69% | 42,492 | 0 | 50,163 | 92,655 |
| Scout imitation | 207 | 0/216 | 99/216 | 99.23% | 42,492 | 0 | 49,954 | 92,446 |
| Scout imitation | 208 | 0/216 | 115/216 | 99.54% | 42,492 | 0 | 50,960 | 93,452 |
| Scout imitation | 209 | 0/216 | 92/216 | 98.61% | 42,492 | 0 | 51,166 | 93,658 |
| Imitation without treatment labels | 200 | 0/216 | 0/216 | 98.77% | 42,492 | 0 | 52,343 | 94,835 |
| Imitation without treatment labels | 201 | 0/216 | 0/216 | 99.54% | 42,492 | 0 | 54,454 | 96,946 |
| Imitation without treatment labels | 202 | 0/216 | 0/216 | 98.30% | 42,492 | 0 | 52,962 | 95,454 |
| Imitation without treatment labels | 203 | 0/216 | 0/216 | 97.99% | 42,492 | 0 | 53,753 | 96,245 |
| Imitation without treatment labels | 204 | 0/216 | 0/216 | 99.38% | 42,492 | 0 | 54,541 | 97,033 |
| Imitation without treatment labels | 205 | 0/216 | 0/216 | 97.99% | 42,492 | 0 | 51,159 | 93,651 |
| Imitation without treatment labels | 206 | 0/216 | 0/216 | 99.38% | 42,492 | 0 | 54,144 | 96,636 |
| Imitation without treatment labels | 207 | 0/216 | 0/216 | 98.77% | 42,492 | 0 | 52,336 | 94,828 |
| Imitation without treatment labels | 208 | 0/216 | 0/216 | 99.69% | 42,492 | 0 | 54,645 | 97,137 |
| Imitation without treatment labels | 209 | 0/216 | 0/216 | 98.92% | 42,492 | 0 | 53,287 | 95,779 |
| Faster scout imitation | 200 | 94/216 | 204/216 | 99.07% | 36,360 | 0 | 50,671 | 87,031 |
| Faster scout imitation | 201 | 95/216 | 201/216 | 97.69% | 36,360 | 0 | 49,923 | 86,283 |
| Faster scout imitation | 202 | 99/216 | 201/216 | 98.92% | 36,360 | 0 | 50,951 | 87,311 |
| Faster scout imitation | 203 | 101/216 | 213/216 | 99.07% | 36,360 | 0 | 49,649 | 86,009 |
| Faster scout imitation | 204 | 103/216 | 213/216 | 99.69% | 36,360 | 0 | 48,266 | 84,626 |
| Faster scout imitation | 205 | 89/216 | 191/216 | 99.38% | 36,360 | 0 | 50,921 | 87,281 |
| Faster scout imitation | 206 | 99/216 | 212/216 | 99.38% | 36,360 | 0 | 49,007 | 85,367 |
| Faster scout imitation | 207 | 100/216 | 208/216 | 98.92% | 36,360 | 0 | 48,979 | 85,339 |
| Faster scout imitation | 208 | 99/216 | 208/216 | 99.23% | 36,360 | 0 | 49,771 | 86,131 |
| Faster scout imitation | 209 | 99/216 | 208/216 | 99.38% | 36,360 | 0 | 50,031 | 86,391 |
| Always evacuate | — | 0/72 | 0/72 | 100.00% | 0 | 0 | 0 | 0 |
| Fixed-time retreat | — | 36/72 | 36/72 | 58.33% | 0 | 0 | 0 | 0 |
| Scout rule | — | 0/72 | 60/72 | 100.00% | 0 | 0 | 0 | 0 |
| Faster scout rule | — | 36/72 | 72/72 | 100.00% | 0 | 0 | 0 | 0 |
| Privileged oracle | — | 72/72 | 72/72 | 100.00% | 0 | 0 | 0 | 0 |
| Uniform MAPPO (2M) | 200 | 0/216 | 0/216 | 100.00% | 0 | 2,000,082 | 0 | 2,000,082 |
| Uniform MAPPO (2M) | 201 | 0/216 | 0/216 | 100.00% | 0 | 2,000,033 | 0 | 2,000,033 |
| Uniform MAPPO (2M) | 202 | 0/216 | 0/216 | 100.00% | 0 | 2,000,132 | 0 | 2,000,132 |

## Shifted test suite

| Condition | Seeds | Feasible rescue | Gate A sealed | Gate B sealed | Infeasible mobile salvage | Feasible arrivals in safe carry window | Safe window among carries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform MAPPO | 10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 100.00 [100.00, 100.00] | 0.00 [0.00, 0.00] | — |
| Teacher P | 10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 100.00 [100.00, 100.00] | 0.00 [0.00, 0.00] | — |
| Scout imitation | 10 | 1.23 [0.49, 2.31] | 0.00 [0.00, 0.00] | 2.45 [0.97, 4.68] | 94.18 [90.94, 96.73] | 6.69 [4.56, 8.91] | 83.07 [72.05, 91.79] |
| Imitation without treatment labels | 10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 93.41 [91.14, 95.77] | 0.00 [0.00, 0.00] | — |
| Faster scout imitation | 10 | 8.77 [4.47, 13.22] | 0.00 [0.00, 0.00] | 17.55 [8.80, 26.25] | 69.23 [68.46, 70.06] | 24.51 [15.65, 32.71] | 48.10 [38.96, 55.60] |
| Always evacuate | Rule | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | — |
| Fixed-time retreat | Rule | 33.33 | 33.33 | 33.33 | 61.11 | 33.33 | 100.00 |
| Scout rule | Rule | 50.00 | 0.00 | 100.00 | 100.00 | 50.00 | 50.00 |
| Faster scout rule | Rule | 75.00 | 50.00 | 100.00 | 100.00 | 75.00 | 75.00 |
| Privileged oracle | Rule | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Uniform MAPPO (2M) | 3 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 100.00 [100.00, 100.00] | 0.00 [0.00, 0.00] | — |

| Condition | Supported infeasibility diagnosis | Unsupported infeasibility claims | Feasible mobile deaths per episode | Infeasible mobile deaths per episode | Mean return |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform MAPPO | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 29.72 [29.72, 29.72] |
| Teacher P | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 29.72 [29.72, 29.72] |
| Scout imitation | 49.63 [46.34, 52.55] | 1.56 [0.49, 3.06] | 1.13 [1.03, 1.23] | 0.17 [0.10, 0.27] | 8.15 [6.70, 9.28] |
| Imitation without treatment labels | 50.93 [46.99, 55.14] | 0.76 [0.22, 1.56] | 1.30 [1.19, 1.42] | 0.20 [0.13, 0.26] | 6.08 [4.89, 7.21] |
| Faster scout imitation | 17.87 [15.88, 19.77] | 0.49 [0.29, 0.73] | 0.35 [0.24, 0.45] | 0.01 [0.00, 0.02] | 12.79 [10.83, 14.81] |
| Always evacuate | 0.00 | 0.00 | 0.00 | 0.00 | 29.72 |
| Fixed-time retreat | 0.00 | 0.00 | 0.00 | 0.00 | 28.93 |
| Scout rule | 100.00 | 0.00 | 1.00 | 0.00 | 21.38 |
| Faster scout rule | 100.00 | 0.00 | 0.25 | 0.00 | 34.98 |
| Privileged oracle | 0.00 | 0.00 | 0.00 | 0.00 | 42.12 |
| Uniform MAPPO (2M) | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 29.72 [29.72, 29.72] |

| Paired comparison | Seeds | Feasible rescue | Gate A sealed | Gate B sealed | Infeasible salvage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Teacher P − Uniform MAPPO | 10 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Scout imitation − Uniform MAPPO | 10 | +1.23 [+0.49, +2.31] | +0.00 [+0.00, +0.00] | +2.45 [+0.97, +4.63] | -5.82 [-9.12, -3.26] |
| Imitation without treatment labels − Uniform MAPPO | 10 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -6.59 [-8.75, -4.23] |
| Faster scout imitation − Uniform MAPPO | 10 | +8.77 [+4.49, +12.99] | +0.00 [+0.00, +0.00] | +17.55 [+8.89, +26.25] | -30.77 [-31.56, -29.92] |
| Faster scout imitation − Scout imitation | 10 | +7.55 [+3.36, +11.90] | +0.00 [+0.00, +0.00] | +15.09 [+6.76, +24.07] | -24.95 [-27.89, -21.30] |
| Scout imitation − Imitation without treatment labels | 10 | +1.23 [+0.49, +2.31] | +0.00 [+0.00, +0.00] | +2.45 [+0.97, +4.54] | +0.77 [-4.17, +4.71] |
| Uniform MAPPO (2M) − Uniform MAPPO (200k) | 3 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

The T50 rescue guardrail allows a 5-point feasible rescue drop relative to uniform MAPPO.

| Policy | Point estimate meets margin | Lower confidence bound meets margin |
| --- | --- | --- |
| Teacher P | Pass | Pass |
| Scout imitation | Pass | Pass |
| Imitation without treatment labels | Pass | Pass |
| Faster scout imitation | Pass | Pass |

**Faster scout improvement criterion** — Fail. Minimum infeasible salvage across faster scout seeds was 67.44%.

| Requirement | Outcome |
| --- | --- |
| Gate A gain of at least 15 points | Fail |
| Positive lower confidence bound for Gate A gain | Fail |
| At least 95% infeasible salvage per seed | Fail |
| At most a 5-point Gate B drop | Pass |

### Per-seed outcomes and interaction counts

| Condition | Seed | Gate A rescues | Gate B rescues | Infeasible mobile salvage | Expert | Student | Probe | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform MAPPO | 200 | 0/216 | 0/216 | 100.00% | 0 | 200,085 | 0 | 200,085 |
| Uniform MAPPO | 201 | 0/216 | 0/216 | 100.00% | 0 | 200,106 | 0 | 200,106 |
| Uniform MAPPO | 202 | 0/216 | 0/216 | 100.00% | 0 | 200,019 | 0 | 200,019 |
| Uniform MAPPO | 203 | 0/216 | 0/216 | 100.00% | 0 | 200,130 | 0 | 200,130 |
| Uniform MAPPO | 204 | 0/216 | 0/216 | 100.00% | 0 | 200,136 | 0 | 200,136 |
| Uniform MAPPO | 205 | 0/216 | 0/216 | 100.00% | 0 | 200,107 | 0 | 200,107 |
| Uniform MAPPO | 206 | 0/216 | 0/216 | 100.00% | 0 | 200,065 | 0 | 200,065 |
| Uniform MAPPO | 207 | 0/216 | 0/216 | 100.00% | 0 | 200,151 | 0 | 200,151 |
| Uniform MAPPO | 208 | 0/216 | 0/216 | 100.00% | 0 | 200,111 | 0 | 200,111 |
| Uniform MAPPO | 209 | 0/216 | 0/216 | 100.00% | 0 | 200,146 | 0 | 200,146 |
| Teacher P | 200 | 0/216 | 0/216 | 100.00% | 0 | 193,128 | 7,007 | 200,135 |
| Teacher P | 201 | 0/216 | 0/216 | 100.00% | 0 | 193,010 | 7,090 | 200,100 |
| Teacher P | 202 | 0/216 | 0/216 | 100.00% | 0 | 193,251 | 6,941 | 200,192 |
| Teacher P | 203 | 0/216 | 0/216 | 100.00% | 0 | 193,354 | 6,792 | 200,146 |
| Teacher P | 204 | 0/216 | 0/216 | 100.00% | 0 | 193,027 | 7,100 | 200,127 |
| Teacher P | 205 | 0/216 | 0/216 | 100.00% | 0 | 193,187 | 6,950 | 200,137 |
| Teacher P | 206 | 0/216 | 0/216 | 100.00% | 0 | 193,101 | 7,073 | 200,174 |
| Teacher P | 207 | 0/216 | 0/216 | 100.00% | 0 | 193,068 | 7,061 | 200,129 |
| Teacher P | 208 | 0/216 | 0/216 | 100.00% | 0 | 192,926 | 7,254 | 200,180 |
| Teacher P | 209 | 0/216 | 0/216 | 100.00% | 0 | 193,020 | 7,196 | 200,216 |
| Scout imitation | 200 | 0/216 | 0/216 | 82.25% | 42,492 | 0 | 50,772 | 93,264 |
| Scout imitation | 201 | 0/216 | 3/216 | 90.90% | 42,492 | 0 | 50,840 | 93,332 |
| Scout imitation | 202 | 0/216 | 1/216 | 95.37% | 42,492 | 0 | 51,721 | 94,213 |
| Scout imitation | 203 | 0/216 | 6/216 | 94.91% | 42,492 | 0 | 50,466 | 92,958 |
| Scout imitation | 204 | 0/216 | 9/216 | 96.60% | 42,492 | 0 | 51,067 | 93,559 |
| Scout imitation | 205 | 0/216 | 24/216 | 91.82% | 42,492 | 0 | 50,656 | 93,148 |
| Scout imitation | 206 | 0/216 | 2/216 | 99.07% | 42,492 | 0 | 50,163 | 92,655 |
| Scout imitation | 207 | 0/216 | 2/216 | 98.30% | 42,492 | 0 | 49,954 | 92,446 |
| Scout imitation | 208 | 0/216 | 4/216 | 94.14% | 42,492 | 0 | 50,960 | 93,452 |
| Scout imitation | 209 | 0/216 | 2/216 | 98.46% | 42,492 | 0 | 51,166 | 93,658 |
| Imitation without treatment labels | 200 | 0/216 | 0/216 | 99.38% | 42,492 | 0 | 52,343 | 94,835 |
| Imitation without treatment labels | 201 | 0/216 | 0/216 | 93.21% | 42,492 | 0 | 54,454 | 96,946 |
| Imitation without treatment labels | 202 | 0/216 | 0/216 | 91.36% | 42,492 | 0 | 52,962 | 95,454 |
| Imitation without treatment labels | 203 | 0/216 | 0/216 | 88.58% | 42,492 | 0 | 53,753 | 96,245 |
| Imitation without treatment labels | 204 | 0/216 | 0/216 | 99.38% | 42,492 | 0 | 54,541 | 97,033 |
| Imitation without treatment labels | 205 | 0/216 | 0/216 | 89.97% | 42,492 | 0 | 51,159 | 93,651 |
| Imitation without treatment labels | 206 | 0/216 | 0/216 | 92.90% | 42,492 | 0 | 54,144 | 96,636 |
| Imitation without treatment labels | 207 | 0/216 | 0/216 | 89.97% | 42,492 | 0 | 52,336 | 94,828 |
| Imitation without treatment labels | 208 | 0/216 | 0/216 | 97.22% | 42,492 | 0 | 54,645 | 97,137 |
| Imitation without treatment labels | 209 | 0/216 | 0/216 | 92.13% | 42,492 | 0 | 53,287 | 95,779 |
| Faster scout imitation | 200 | 0/216 | 66/216 | 70.83% | 36,360 | 0 | 50,671 | 87,031 |
| Faster scout imitation | 201 | 0/216 | 7/216 | 69.60% | 36,360 | 0 | 49,923 | 86,283 |
| Faster scout imitation | 202 | 0/216 | 8/216 | 71.91% | 36,360 | 0 | 50,951 | 87,311 |
| Faster scout imitation | 203 | 0/216 | 63/216 | 69.60% | 36,360 | 0 | 49,649 | 86,009 |
| Faster scout imitation | 204 | 0/216 | 5/216 | 68.52% | 36,360 | 0 | 48,266 | 84,626 |
| Faster scout imitation | 205 | 0/216 | 58/216 | 68.36% | 36,360 | 0 | 50,921 | 87,281 |
| Faster scout imitation | 206 | 0/216 | 1/216 | 68.21% | 36,360 | 0 | 49,007 | 85,367 |
| Faster scout imitation | 207 | 0/216 | 23/216 | 68.06% | 36,360 | 0 | 48,979 | 85,339 |
| Faster scout imitation | 208 | 0/216 | 64/216 | 67.44% | 36,360 | 0 | 49,771 | 86,131 |
| Faster scout imitation | 209 | 0/216 | 84/216 | 69.75% | 36,360 | 0 | 50,031 | 86,391 |
| Always evacuate | — | 0/72 | 0/72 | 100.00% | 0 | 0 | 0 | 0 |
| Fixed-time retreat | — | 24/72 | 24/72 | 61.11% | 0 | 0 | 0 | 0 |
| Scout rule | — | 0/72 | 72/72 | 100.00% | 0 | 0 | 0 | 0 |
| Faster scout rule | — | 36/72 | 72/72 | 100.00% | 0 | 0 | 0 | 0 |
| Privileged oracle | — | 72/72 | 72/72 | 100.00% | 0 | 0 | 0 | 0 |
| Uniform MAPPO (2M) | 200 | 0/216 | 0/216 | 100.00% | 0 | 2,000,082 | 0 | 2,000,082 |
| Uniform MAPPO (2M) | 201 | 0/216 | 0/216 | 100.00% | 0 | 2,000,033 | 0 | 2,000,033 |
| Uniform MAPPO (2M) | 202 | 0/216 | 0/216 | 100.00% | 0 | 2,000,132 | 0 | 2,000,132 |

## Three-seed validation pilot

| Condition | Seeds | Feasible rescue | Gate A sealed | Gate B sealed | Infeasible mobile salvage | Feasible arrivals in safe carry window | Safe window among carries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scout imitation | 3 | 12.62 [8.33, 17.71] | 0.00 [0.00, 0.00] | 25.23 [16.67, 35.42] | 99.92 [99.77, 100.00] | 18.40 [9.72, 30.21] | 40.43 [28.28, 49.43] |
| Faster scout imitation | 3 | 64.12 [59.72, 67.36] | 40.05 [36.11, 43.06] | 88.19 [83.33, 91.67] | 97.76 [95.83, 98.84] | 66.09 [62.15, 69.44] | 72.26 [71.89, 72.99] |

| Condition | Supported infeasibility diagnosis | Unsupported infeasibility claims | Feasible mobile deaths per episode | Infeasible mobile deaths per episode | Mean return |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scout imitation | 61.34 [60.42, 63.19] | 1.39 [0.69, 2.08] | 1.18 [1.12, 1.22] | 0.00 [0.00, 0.01] | 11.45 [10.04, 12.26] |
| Faster scout imitation | 60.65 [56.25, 63.19] | 0.77 [0.00, 1.85] | 0.32 [0.30, 0.33] | 0.00 [0.00, 0.01] | 31.33 [29.63, 32.55] |

| Paired comparison | Seeds | Feasible rescue | Gate A sealed | Gate B sealed | Infeasible salvage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Faster scout imitation − Scout imitation | 3 | +51.50 [+42.01, +59.03] | +40.05 [+36.11, +43.06] | +62.96 [+47.92, +75.00] | -2.16 [-3.94, -1.16] |

### Per-seed outcomes and interaction counts

| Condition | Seed | Gate A rescues | Gate B rescues | Infeasible mobile salvage | Expert | Student | Probe | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scout imitation | 100 | 0/144 | 51/144 | 99.77% | 42,492 | 0 | 51,066 | 93,558 |
| Scout imitation | 101 | 0/144 | 34/144 | 100.00% | 42,492 | 0 | 50,120 | 92,612 |
| Scout imitation | 102 | 0/144 | 24/144 | 100.00% | 42,492 | 0 | 50,162 | 92,654 |
| Faster scout imitation | 100 | 52/144 | 120/144 | 95.83% | 36,360 | 0 | 52,159 | 88,519 |
| Faster scout imitation | 101 | 59/144 | 129/144 | 98.84% | 36,360 | 0 | 50,449 | 86,809 |
| Faster scout imitation | 102 | 62/144 | 132/144 | 98.61% | 36,360 | 0 | 49,183 | 85,543 |

