# Matched grid-size pilot results

Actor rows show means over three matched training seeds. Each checkpoint drew three sampled action streams on each held-out world. Salvage is the fraction of mobile agents who reached shelter after a two-gate closure. The minimum is the worst held-out seed for each cell.

| Training grid | Test grid | Rescue | Gate A at 12 | Gate A at 16 | Gate B | Infeasible salvage | Worst seed salvage | All seeds ≥95% |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 8×8 | 8×8 | 94.83% | 94.44% | 96.91% | 93.98% | 98.82% | 98.15% | Yes |
| 8×8 | 16×16 | 0.00% | 0.00% | 0.00% | 0.00% | 23.92% | 21.91% | No |
| 16×16 | 8×8 | 18.83% | 0.93% | 0.00% | 37.19% | 93.00% | 81.94% | No |
| 16×16 | 16×16 | 94.83% | 96.30% | 93.21% | 94.91% | 99.18% | 98.92% | Yes |

## Rescue milestones

The denominator is all feasible trials in each seed.

| Training grid | Test grid | Kit pickup | Treatment positions | Treatment starts | Carry | Safe carry | Patient at shelter |
|---|---|---:|---:|---:|---:|---:|---:|
| 8×8 | 8×8 | 100.00% | 97.45% | 97.45% | 96.99% | 96.22% | 95.37% |
| 8×8 | 16×16 | 65.12% | 11.27% | 11.27% | 10.57% | 6.48% | 0.08% |
| 16×16 | 8×8 | 98.46% | 59.26% | 58.64% | 57.56% | 48.61% | 39.81% |
| 16×16 | 16×16 | 99.85% | 97.15% | 97.07% | 96.84% | 96.45% | 95.52% |

## Scripted witnesses

| Grid | Policy | Full rescues | Infeasible agents sheltered | Mean patient arrival tick |
|---|---|---:|---:|---:|
| 8×8 | scout | 144 / 144 | 216 / 216 | 42.00 |
| 8×8 | oracle | 144 / 144 | 216 / 216 | 33.50 |
| 16×16 | scout | 144 / 144 | 216 / 216 | 54.00 |
| 16×16 | oracle | 144 / 144 | 216 / 216 | 45.50 |

## Paired effects

Changes are in percentage points with seed-bootstrap 95% intervals. The intervals describe a three-seed pilot.

| Comparison | Feasible rescue | Gate A | Gate B | Infeasible salvage |
|---|---:|---:|---:|---:|
| Native size change | +0.00 [-1.16, +0.93] | -0.93 [-1.85, +0.46] | +0.93 [-0.46, +1.85] | +0.36 [-0.46, +1.23] |
| Train on 16 instead of 8, test on 16 | +94.83 [+93.75, +95.83] | +94.75 [+93.06, +96.30] | +94.91 [+94.44, +95.37] | +75.26 [+73.30, +77.01] |
| Train on 16 instead of 8, test on 8 | -76.00 [-89.81, -54.17] | -95.22 [-96.76, -93.52] | -56.79 [-84.26, -14.81] | -5.81 [-16.98, +0.15] |

## Training costs

| Grid | Seed | Expert decisions | Validation steps |
|---|---:|---:|---:|
| 8×8 | 500 | 37,800 | 50,600 |
| 8×8 | 501 | 37,800 | 49,838 |
| 8×8 | 502 | 37,800 | 51,646 |
| 16×16 | 500 | 46,440 | 60,600 |
| 16×16 | 501 | 46,440 | 60,229 |
| 16×16 | 502 | 46,440 | 60,713 |
