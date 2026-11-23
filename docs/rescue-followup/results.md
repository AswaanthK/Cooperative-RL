# Rescue timing and layout follow-up results

The archived actors reproduced 12,960 nominal and shifted episodes on salvage, deaths, rescue, charged ticks and carry milestones. Learned policies use three matched action draws per world. Rule policies use one. The tables report seed means and the lowest single-seed salvage. The JSON includes every per-seed outcome and paired intervals.

## Archived actors and the crossing intervention

| Layout | Policy | Feasible rescue | Infeasible salvage | Minimum salvage | I trials with agent across at seal | Agents across at seal | Agents across at horizon |
|---|---|---:|---:|---:|---:|---:|---:|
| Nominal | Saved actor | 70.30% | 99.07% | 97.69% | 55/2,160 | 55 | 55 |
| Nominal | Crossing guard | 70.30% | 99.89% | 99.69% | 0/2,160 | 0 | 0 |
| Nominal | Guard + retreat | 70.30% | 99.95% | 99.69% | 0/2,160 | 0 | 0 |
| Kit only | Saved actor | 19.07% | 69.24% | 67.44% | 1,959/2,160 | 1,976 | 1,978 |
| Kit only | Crossing guard | 40.14% | 98.64% | 95.99% | 0/2,160 | 0 | 0 |
| Kit only | Guard + retreat | 40.14% | 99.52% | 96.45% | 0/2,160 | 0 | 0 |
| Patient only | Saved actor | 20.19% | 99.07% | 97.69% | 55/2,160 | 55 | 55 |
| Patient only | Crossing guard | 20.09% | 99.89% | 99.69% | 0/2,160 | 0 | 0 |
| Patient only | Guard + retreat | 20.09% | 99.95% | 99.69% | 0/2,160 | 0 | 0 |
| Kit + patient | Saved actor | 8.77% | 69.23% | 67.44% | 1,959/2,160 | 1,977 | 1,979 |
| Kit + patient | Crossing guard | 20.19% | 98.64% | 95.99% | 0/2,160 | 0 | 0 |
| Kit + patient | Guard + retreat | 20.19% | 99.52% | 96.45% | 0/2,160 | 0 | 0 |

## Scripted staging change

| Held-out placement | Rule | Late Gate A rescues | Late Gate A safe carry | Feasible rescue | Infeasible salvage |
|---|---|---:|---:|---:|---:|
| Nominal | Original faster scout | 0/36 | 0 | 75.00% | 100.00% |
| Nominal | Shared-post scout | 36/36 | 36 | 100.00% | 100.00% |
| Kit only | Original faster scout | 0/36 | 0 | 75.00% | 100.00% |
| Kit only | Shared-post scout | 36/36 | 36 | 100.00% | 100.00% |
| Patient only | Original faster scout | 0/36 | 0 | 75.00% | 100.00% |
| Patient only | Shared-post scout | 0/36 | 0 | 75.00% | 100.00% |
| Kit + patient | Original faster scout | 0/36 | 0 | 75.00% | 100.00% |
| Kit + patient | Shared-post scout | 0/36 | 0 | 75.00% | 100.00% |
| Upper kit | Original faster scout | 0/36 | 0 | 75.00% | 100.00% |
| Upper kit | Shared-post scout | 0/36 | 0 | 75.00% | 100.00% |
| Lower kit | Original faster scout | 0/36 | 0 | 75.00% | 100.00% |
| Lower kit | Shared-post scout | 0/36 | 0 | 75.00% | 100.00% |

## Matched three-seed imitation pilot

| Layout | Training condition | Feasible rescue | Gate A at 12 | Gate A at 16 | Gate B | Infeasible salvage | Minimum salvage | All seeds ≥95% |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Nominal | Original teacher / nominal / local | 69.98% | 89.81% | 0.31% | 94.91% | 98.56% | 97.84% | Yes |
| Nominal | Shared post / nominal / local | 94.37% | 95.37% | 93.83% | 94.14% | 98.92% | 97.53% | Yes |
| Nominal | Shared post / nominal / local + guard and retreat | 94.52% | 95.06% | 94.14% | 94.44% | 100.00% | 100.00% | Yes |
| Nominal | Shared post / nominal / blueprint | 86.34% | 85.49% | 82.41% | 88.73% | 98.46% | 97.84% | Yes |
| Nominal | Shared post / varied / local | 85.49% | 88.89% | 84.57% | 84.26% | 98.61% | 97.38% | Yes |
| Nominal | Shared post / varied / local + guard and retreat | 85.80% | 88.89% | 85.19% | 84.57% | 99.13% | 97.38% | Yes |
| Nominal | Shared post / varied / blueprint | 82.10% | 87.35% | 79.94% | 80.56% | 97.38% | 95.99% | Yes |
| Nominal | Shared post / varied / blueprint + guard and retreat | 82.41% | 87.65% | 79.94% | 81.02% | 99.23% | 98.77% | Yes |
| Kit only | Original teacher / nominal / local | 20.06% | 4.01% | 2.16% | 37.04% | 70.11% | 69.14% | No |
| Kit only | Shared post / nominal / local | 0.23% | 0.31% | 0.31% | 0.15% | 72.17% | 70.68% | No |
| Kit only | Shared post / nominal / local + guard and retreat | 0.31% | 0.00% | 0.00% | 0.62% | 100.00% | 100.00% | Yes |
| Kit only | Shared post / nominal / blueprint | 2.39% | 2.78% | 1.85% | 2.47% | 71.97% | 70.83% | No |
| Kit only | Shared post / varied / local | 43.06% | 38.58% | 35.80% | 48.92% | 98.10% | 97.53% | Yes |
| Kit only | Shared post / varied / local + guard and retreat | 43.75% | 38.89% | 35.80% | 50.15% | 99.74% | 99.54% | Yes |
| Kit only | Shared post / varied / blueprint | 18.98% | 16.67% | 16.98% | 21.14% | 94.14% | 87.96% | No |
| Kit only | Shared post / varied / blueprint + guard and retreat | 19.06% | 17.28% | 16.98% | 20.99% | 99.69% | 99.54% | Yes |
| Patient only | Original teacher / nominal / local | 26.77% | 0.00% | 0.00% | 53.55% | 98.66% | 98.15% | Yes |
| Patient only | Shared post / nominal / local | 0.93% | 0.00% | 0.00% | 1.85% | 98.97% | 97.53% | Yes |
| Patient only | Shared post / nominal / local + guard and retreat | 0.77% | 0.00% | 0.00% | 1.54% | 100.00% | 100.00% | Yes |
| Patient only | Shared post / nominal / blueprint | 12.81% | 0.00% | 0.00% | 25.62% | 98.41% | 97.84% | Yes |
| Patient only | Shared post / varied / local | 8.18% | 0.00% | 0.00% | 16.36% | 98.61% | 97.38% | Yes |
| Patient only | Shared post / varied / local + guard and retreat | 8.26% | 0.00% | 0.00% | 16.51% | 99.13% | 97.38% | Yes |
| Patient only | Shared post / varied / blueprint | 12.73% | 0.93% | 0.00% | 25.00% | 97.53% | 96.60% | Yes |
| Patient only | Shared post / varied / blueprint + guard and retreat | 13.19% | 0.93% | 0.00% | 25.93% | 99.28% | 98.77% | Yes |
| Kit + patient | Original teacher / nominal / local | 14.66% | 0.00% | 0.00% | 29.32% | 70.11% | 69.14% | No |
| Kit + patient | Shared post / nominal / local | 0.00% | 0.00% | 0.00% | 0.00% | 72.17% | 70.68% | No |
| Kit + patient | Shared post / nominal / local + guard and retreat | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 100.00% | Yes |
| Kit + patient | Shared post / nominal / blueprint | 0.23% | 0.00% | 0.00% | 0.46% | 72.07% | 71.30% | No |
| Kit + patient | Shared post / varied / local | 11.03% | 1.23% | 0.00% | 21.45% | 98.10% | 97.53% | Yes |
| Kit + patient | Shared post / varied / local + guard and retreat | 11.27% | 1.23% | 0.00% | 21.91% | 99.74% | 99.54% | Yes |
| Kit + patient | Shared post / varied / blueprint | 5.71% | 1.54% | 0.00% | 10.65% | 93.93% | 87.96% | No |
| Kit + patient | Shared post / varied / blueprint + guard and retreat | 5.48% | 1.54% | 0.00% | 10.19% | 99.69% | 99.54% | Yes |
| Upper kit | Original teacher / nominal / local | 0.62% | 0.00% | 0.31% | 1.08% | 83.28% | 77.78% | No |
| Upper kit | Shared post / nominal / local | 0.00% | 0.00% | 0.00% | 0.00% | 82.56% | 73.92% | No |
| Upper kit | Shared post / nominal / local + guard and retreat | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 100.00% | Yes |
| Upper kit | Shared post / nominal / blueprint | 0.00% | 0.00% | 0.00% | 0.00% | 92.75% | 88.43% | No |
| Upper kit | Shared post / varied / local | 0.00% | 0.00% | 0.00% | 0.00% | 99.13% | 98.77% | Yes |
| Upper kit | Shared post / varied / local + guard and retreat | 0.00% | 0.00% | 0.00% | 0.00% | 99.43% | 99.23% | Yes |
| Upper kit | Shared post / varied / blueprint | 0.00% | 0.00% | 0.00% | 0.00% | 98.61% | 97.69% | Yes |
| Upper kit | Shared post / varied / blueprint + guard and retreat | 0.00% | 0.00% | 0.00% | 0.00% | 99.90% | 99.85% | Yes |
| Lower kit | Original teacher / nominal / local | 6.25% | 0.00% | 0.00% | 12.50% | 94.60% | 89.51% | No |
| Lower kit | Shared post / nominal / local | 0.00% | 0.00% | 0.00% | 0.00% | 96.35% | 91.67% | No |
| Lower kit | Shared post / nominal / local + guard and retreat | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 100.00% | Yes |
| Lower kit | Shared post / nominal / blueprint | 0.00% | 0.00% | 0.00% | 0.00% | 96.24% | 92.90% | No |
| Lower kit | Shared post / varied / local | 0.39% | 0.00% | 0.00% | 0.77% | 91.41% | 79.63% | No |
| Lower kit | Shared post / varied / local + guard and retreat | 0.39% | 0.00% | 0.00% | 0.77% | 90.33% | 74.54% | No |
| Lower kit | Shared post / varied / blueprint | 1.23% | 0.62% | 0.00% | 2.16% | 87.96% | 82.56% | No |
| Lower kit | Shared post / varied / blueprint + guard and retreat | 1.08% | 0.00% | 0.00% | 2.16% | 90.38% | 85.19% | No |
| Five changed placements | Original teacher / nominal / local | 13.67% | 0.80% | 0.49% | 26.70% | 83.35% | 80.90% | No |
| Five changed placements | Shared post / nominal / local | 0.23% | 0.06% | 0.06% | 0.40% | 84.44% | 83.83% | No |
| Five changed placements | Shared post / nominal / local + guard and retreat | 0.22% | 0.00% | 0.00% | 0.43% | 100.00% | 100.00% | Yes |
| Five changed placements | Shared post / nominal / blueprint | 3.09% | 0.56% | 0.37% | 5.71% | 86.29% | 85.77% | No |
| Five changed placements | Shared post / varied / local | 12.53% | 7.96% | 7.16% | 17.50% | 97.07% | 94.85% | No |
| Five changed placements | Shared post / varied / local + guard and retreat | 12.73% | 8.02% | 7.16% | 17.87% | 97.67% | 94.63% | No |
| Five changed placements | Shared post / varied / blueprint | 7.73% | 3.95% | 3.40% | 11.79% | 94.43% | 92.72% | No |
| Five changed placements | Shared post / varied / blueprint + guard and retreat | 7.76% | 3.95% | 3.40% | 11.85% | 97.79% | 96.64% | Yes |

### Paired differences

Changes are in percentage points with percentile 95% bootstrap intervals over training seeds. The three-seed intervals describe pilot variability.

| Intervention | Layout | Feasible rescue | Late Gate A rescue | Gate B rescue | Infeasible salvage |
|---|---|---:|---:|---:|---:|
| Crossing guard | Nominal | +0.00 [-0.21, +0.21] | +0.00 [+0.00, +0.00] | -0.05 [-0.42, +0.32] | +0.82 [+0.54, +1.16] |
| Crossing guard | Kit + patient | +11.41 [+1.76, +21.41] | +0.00 [+0.00, +0.00] | +22.82 [+3.84, +41.85] | +29.41 [+28.47, +30.37] |
| Guard + retreat | Nominal | +0.00 [-0.21, +0.23] | +0.00 [+0.00, +0.00] | -0.05 [-0.42, +0.32] | +0.88 [+0.62, +1.25] |
| Guard + retreat | Kit + patient | +11.41 [+1.55, +20.97] | +0.00 [+0.00, +0.00] | +22.82 [+3.43, +42.27] | +30.29 [+29.32, +31.22] |
| Earlier teacher | Nominal | +24.38 [+20.14, +27.08] | +93.52 [+92.59, +95.37] | -0.77 [-5.56, +3.24] | +0.36 [-1.39, +1.85] |
| Earlier teacher | Kit + patient | -14.66 [-37.04, -0.23] | +0.00 [+0.00, +0.00] | -29.32 [-74.07, -0.46] | +2.06 [-0.46, +5.56] |
| Earlier teacher | Five changed placements | -13.44 [-18.01, -10.56] | -0.43 [-1.30, +0.00] | -26.30 [-35.93, -19.35] | +1.09 [-1.02, +3.64] |
| Blueprint with nominal demos | Nominal | -8.02 [-16.67, +3.47] | -11.42 [-19.44, -0.93] | -5.40 [-13.89, +5.09] | -0.46 [-1.70, +1.85] |
| Blueprint with nominal demos | Kit + patient | +0.23 [+0.00, +0.46] | +0.00 [+0.00, +0.00] | +0.46 [+0.00, +0.93] | -0.10 [-3.40, +2.16] |
| Blueprint with nominal demos | Five changed placements | +2.85 [+1.99, +4.17] | +0.31 [+0.00, +0.74] | +5.31 [+3.98, +7.31] | +1.84 [+1.27, +2.31] |
| Blueprint with varied demos | Nominal | -3.40 [-5.56, -2.31] | -4.63 [-6.48, -1.85] | -3.70 [-8.80, -0.93] | -1.23 [-1.39, -0.93] |
| Blueprint with varied demos | Kit + patient | -5.32 [-8.10, -0.69] | +0.00 [+0.00, +0.00] | -10.80 [-18.52, -1.39] | -4.17 [-9.57, -0.77] |
| Blueprint with varied demos | Five changed placements | -4.80 [-9.12, -2.41] | -3.77 [-7.59, -0.19] | -5.71 [-10.65, -1.20] | -2.63 [-5.52, +0.25] |
| Varied demos with local inputs | Nominal | -8.87 [-14.81, -3.94] | -9.26 [-15.74, -4.63] | -9.88 [-16.20, -3.70] | -0.31 [-2.31, +2.01] |
| Varied demos with local inputs | Kit + patient | +11.03 [+4.40, +16.20] | +0.00 [+0.00, +0.00] | +21.45 [+8.80, +32.41] | +25.93 [+22.84, +27.93] |
| Varied demos with local inputs | Five changed placements | +12.30 [+9.72, +16.81] | +7.10 [+4.07, +11.11] | +17.10 [+14.54, +21.85] | +12.62 [+11.02, +13.70] |
| Varied demos with blueprint | Nominal | -4.24 [-9.72, +6.48] | -2.47 [-12.04, +8.33] | -8.18 [-17.59, +2.78] | -1.08 [-2.16, +0.15] |
| Varied demos with blueprint | Kit + patient | +5.48 [+3.24, +7.87] | +0.00 [+0.00, +0.00] | +10.19 [+6.48, +13.43] | +21.86 [+16.67, +25.31] |
| Varied demos with blueprint | Five changed placements | +4.65 [+3.33, +5.32] | +3.02 [+0.56, +5.19] | +6.08 [+1.94, +9.72] | +8.15 [+6.91, +9.32] |
| Guard + retreat for Shared post / nominal / local | Nominal | +0.15 [+0.00, +0.23] | +0.31 [+0.00, +0.93] | +0.31 [+0.00, +0.46] | +1.08 [+0.31, +2.47] |
| Guard + retreat for Shared post / nominal / local | Kit + patient | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +27.83 [+25.31, +29.32] |
| Guard + retreat for Shared post / nominal / local | Five changed placements | -0.02 [-0.05, +0.05] | -0.06 [-0.19, +0.00] | +0.03 [-0.09, +0.09] | +15.56 [+15.03, +16.17] |
| Guard + retreat for Shared post / varied / local | Nominal | +0.31 [+0.00, +0.93] | +0.62 [+0.00, +1.85] | +0.31 [+0.00, +0.93] | +0.51 [+0.00, +1.08] |
| Guard + retreat for Shared post / varied / local | Kit + patient | +0.23 [+0.23, +0.23] | +0.00 [+0.00, +0.00] | +0.46 [+0.46, +0.46] | +1.65 [+0.93, +2.47] |
| Guard + retreat for Shared post / varied / local | Five changed placements | +0.20 [+0.05, +0.32] | +0.00 [+0.00, +0.00] | +0.37 [+0.09, +0.65] | +0.61 [-0.22, +1.67] |
| Guard + retreat for Shared post / varied / blueprint | Nominal | +0.31 [-0.23, +0.69] | +0.00 [-0.93, +0.93] | +0.46 [-0.46, +0.93] | +1.85 [+0.62, +3.09] |
| Guard + retreat for Shared post / varied / blueprint | Kit + patient | -0.23 [-0.69, +0.46] | +0.00 [+0.00, +0.00] | -0.46 [-1.39, +0.93] | +5.76 [+2.16, +11.73] |
| Guard + retreat for Shared post / varied / blueprint | Five changed placements | +0.03 [-0.05, +0.14] | +0.00 [+0.00, +0.00] | +0.06 [+0.00, +0.19] | +3.35 [+1.54, +6.54] |

### Training costs

The counts cover expert decisions and validation interactions per run. All fits were offline imitation.

| Training condition | Seed | Expert decisions | Validation steps | Charged total |
|---|---:|---:|---:|---:|
| Original teacher / nominal / local | 300 | 36,360 | 49,795 | 86,155 |
| Original teacher / nominal / local | 301 | 36,360 | 50,329 | 86,689 |
| Original teacher / nominal / local | 302 | 36,360 | 49,864 | 86,224 |
| Shared post / nominal / local | 300 | 37,800 | 50,419 | 88,219 |
| Shared post / nominal / local | 301 | 37,800 | 49,863 | 87,663 |
| Shared post / nominal / local | 302 | 37,800 | 51,645 | 89,445 |
| Shared post / nominal / blueprint | 300 | 37,800 | 51,938 | 89,738 |
| Shared post / nominal / blueprint | 301 | 37,800 | 53,629 | 91,429 |
| Shared post / nominal / blueprint | 302 | 37,800 | 52,126 | 89,926 |
| Shared post / varied / local | 300 | 37,680 | 56,949 | 94,629 |
| Shared post / varied / local | 301 | 37,680 | 53,022 | 90,702 |
| Shared post / varied / local | 302 | 37,680 | 53,119 | 90,799 |
| Shared post / varied / blueprint | 300 | 37,680 | 56,394 | 94,074 |
| Shared post / varied / blueprint | 301 | 37,680 | 54,949 | 92,629 |
| Shared post / varied / blueprint | 302 | 37,680 | 54,780 | 92,460 |
