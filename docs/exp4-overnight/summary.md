# Exp 4 overnight results

### Held-out nominal suite

| Policy | Seeds | Rescue | Salvage | Deaths/ep | Return | Rescue per seed |
|---|---:|---:|---:|---:|---:|---|
| start | 10 | 70.30 | 99.07 | 0.19 | 33.34 | 69.0 / 68.5 / 69.4 / 72.7 / 73.1 / 64.8 / 72.0 / 71.3 / 71.1 / 71.1 |
| plain_rl_long | 10 | 35.72 | 99.77 | 0.04 | 32.89 | 43.8 / 73.4 / 0.0 / 72.0 / 70.4 / 0.0 / 48.8 / 48.8 / 0.0 / 0.0 |
| demo_only_long | 10 | 70.30 | 99.44 | 0.10 | 34.72 | 63.9 / 70.4 / 71.3 / 70.6 / 73.6 / 67.6 / 72.5 / 69.7 / 73.1 / 70.4 |
| demo_varied_long | 5 | 6.02 | 99.91 | 0.00 | 30.10 | 0.0 / 0.9 / 0.0 / 1.9 / 27.3 |
| teacher_d_layouts | 5 | 8.43 | 99.97 | 0.01 | 30.27 | 34.0 / 0.9 / 0.0 / 5.3 / 1.9 |
| demo_sil | 5 | 71.16 | 99.60 | 0.10 | 35.52 | 70.8 / 68.8 / 71.8 / 72.7 / 71.8 |
| demo_sil_strong | 5 | 72.41 | 99.48 | 0.11 | 35.20 | 72.0 / 72.2 / 70.6 / 74.5 / 72.7 |

**nominal: demo_only_long − plain_rl_long** (10 paired seeds; mean [95% CI]):

- rescue (pp): +34.58 [+16.27, +53.56]
- salvage (pp): -0.32 [-0.68, +0.06]
- return: +1.83 [+0.19, +3.52]
- deaths/ep: +0.07 [+0.02, +0.11]

**nominal: demo_only_long − start** (10 paired seeds; mean [95% CI]):

- rescue (pp): +0.00 [-1.55, +1.32]
- salvage (pp): +0.37 [+0.11, +0.62]
- return: +1.38 [+0.59, +2.18]
- deaths/ep: -0.09 [-0.14, -0.05]

**nominal: plain_rl_long − start** (10 paired seeds; mean [95% CI]):

- rescue (pp): -34.58 [-53.03, -16.64]
- salvage (pp): +0.69 [+0.37, +1.03]
- return: -0.45 [-2.07, +1.09]
- deaths/ep: -0.16 [-0.19, -0.11]

**nominal: demo_sil − demo_only_long** (5 paired seeds; mean [95% CI]):

- rescue (pp): +1.20 [-1.30, +4.26]
- salvage (pp): +0.15 [+0.00, +0.34]
- return: +1.35 [+0.44, +2.52]
- deaths/ep: -0.05 [-0.10, -0.02]

**nominal: demo_sil_strong − demo_only_long** (5 paired seeds; mean [95% CI]):

- rescue (pp): +2.45 [-0.28, +5.51]
- salvage (pp): +0.03 [-0.65, +0.56]
- return: +1.03 [+0.63, +1.42]
- deaths/ep: -0.04 [-0.09, -0.01]

### Held-out shifted suite

| Policy | Seeds | Rescue | Salvage | Deaths/ep | Return | Rescue per seed |
|---|---:|---:|---:|---:|---:|---|
| start | 10 | 8.77 | 69.23 | 0.24 | 12.79 | 15.3 / 1.6 / 1.9 / 14.6 / 1.2 / 13.4 / 0.2 / 5.3 / 14.8 / 19.4 |
| plain_rl_long | 10 | 2.01 | 81.79 | 0.06 | 21.66 | 5.8 / 0.2 / 0.0 / 4.9 / 1.9 / 0.0 / 0.0 / 7.4 / 0.0 / 0.0 |
| demo_only_long | 10 | 12.11 | 72.16 | 0.14 | 15.54 | 29.4 / 13.2 / 13.9 / 2.5 / 3.5 / 6.5 / 1.6 / 1.2 / 34.0 / 15.3 |
| demo_varied_long | 5 | 0.88 | 94.01 | 0.02 | 26.62 | 0.5 / 0.0 / 0.0 / 0.0 / 3.9 |
| teacher_d_layouts | 5 | 0.14 | 95.00 | 0.01 | 27.41 | 0.7 / 0.0 / 0.0 / 0.0 / 0.0 |
| demo_sil | 5 | 17.41 | 70.65 | 0.10 | 18.88 | 21.1 / 22.2 / 11.6 / 29.2 / 3.0 |
| demo_sil_strong | 5 | 14.91 | 71.64 | 0.09 | 16.49 | 32.2 / 1.9 / 0.9 / 39.6 / 0.0 |

**shifted: demo_only_long − plain_rl_long** (10 paired seeds; mean [95% CI]):

- rescue (pp): +10.09 [+3.29, +17.45]
- salvage (pp): -9.63 [-18.75, -0.90]
- return: -6.12 [-9.20, -2.87]
- deaths/ep: +0.07 [+0.03, +0.14]

**shifted: demo_only_long − start** (10 paired seeds; mean [95% CI]):

- rescue (pp): +3.33 [-2.66, +9.40]
- salvage (pp): +2.93 [+1.27, +4.60]
- return: +2.75 [+0.07, +5.16]
- deaths/ep: -0.10 [-0.17, -0.03]

**shifted: plain_rl_long − start** (10 paired seeds; mean [95% CI]):

- rescue (pp): -6.76 [-11.34, -2.57]
- salvage (pp): +12.56 [+3.58, +21.93]
- return: +8.87 [+5.51, +12.46]
- deaths/ep: -0.17 [-0.23, -0.13]

**shifted: demo_sil − demo_only_long** (5 paired seeds; mean [95% CI]):

- rescue (pp): +4.91 [-4.35, +16.11]
- salvage (pp): -1.57 [-3.09, +0.34]
- return: +3.90 [-0.08, +8.24]
- deaths/ep: -0.08 [-0.21, +0.03]

**shifted: demo_sil_strong − demo_only_long** (5 paired seeds; mean [95% CI]):

- rescue (pp): +2.41 [-10.42, +20.51]
- salvage (pp): -0.59 [-3.12, +1.70]
- return: +1.51 [-2.32, +8.16]
- deaths/ep: -0.08 [-0.26, +0.05]

### Mean over 6 held-out placements

| Policy | Seeds | Rescue | Salvage | Deaths/ep | Return | Rescue per seed |
|---|---:|---:|---:|---:|---:|---|
| demo_only_long | 5 | 3.24 | 81.34 | 0.27 | 15.75 | 5.1 / 2.9 / 2.6 / 3.0 / 2.6 |
| demo_varied_long | 5 | 0.15 | 98.91 | 0.01 | 29.04 | 0.1 / 0.0 / 0.0 / 0.0 / 0.7 |
| teacher_d_layouts | 5 | 0.03 | 98.34 | 0.00 | 29.04 | 0.1 / 0.0 / 0.0 / 0.0 / 0.0 |

**held-out placements: teacher_d_layouts − demo_varied_long** (5 paired seeds; mean [95% CI]):

- rescue (pp): -0.12 [-0.39, +0.03]
- salvage (pp): -0.58 [-3.96, +2.40]
- return: +0.00 [-1.10, +1.12]
- deaths/ep: -0.00 [-0.01, +0.00]

**held-out placements: demo_varied_long − demo_only_long** (5 paired seeds; mean [95% CI]):

- rescue (pp): -3.09 [-4.14, -2.33]
- salvage (pp): +17.57 [+11.88, +23.06]
- return: +13.29 [+9.04, +17.38]
- deaths/ep: -0.27 [-0.41, -0.14]

### Placement: nominal

| Policy | Seeds | Rescue | Salvage | Deaths/ep | Return | Rescue per seed |
|---|---:|---:|---:|---:|---:|---|
| demo_only_long | 5 | 69.95 | 99.44 | 0.15 | 34.17 | 63.9 / 70.4 / 71.3 / 70.6 / 73.6 |
| demo_varied_long | 5 | 6.02 | 99.91 | 0.00 | 30.10 | 0.0 / 0.9 / 0.0 / 1.9 / 27.3 |
| teacher_d_layouts | 5 | 8.43 | 99.97 | 0.01 | 30.27 | 34.0 / 0.9 / 0.0 / 5.3 / 1.9 |

### Placement: shifted

| Policy | Seeds | Rescue | Salvage | Deaths/ep | Return | Rescue per seed |
|---|---:|---:|---:|---:|---:|---|
| demo_only_long | 5 | 12.50 | 72.22 | 0.18 | 14.98 | 29.4 / 13.2 / 13.9 / 2.5 / 3.5 |
| demo_varied_long | 5 | 0.88 | 94.01 | 0.02 | 26.62 | 0.5 / 0.0 / 0.0 / 0.0 / 3.9 |
| teacher_d_layouts | 5 | 0.14 | 95.00 | 0.01 | 27.41 | 0.7 / 0.0 / 0.0 / 0.0 / 0.0 |

### Placement: lower_kit

| Policy | Seeds | Rescue | Salvage | Deaths/ep | Return | Rescue per seed |
|---|---:|---:|---:|---:|---:|---|
| demo_only_long | 5 | 4.68 | 90.77 | 0.40 | 16.08 | 1.4 / 4.2 / 1.6 / 13.4 / 2.8 |
| demo_varied_long | 5 | 0.00 | 99.48 | 0.01 | 28.79 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| teacher_d_layouts | 5 | 0.00 | 95.83 | 0.00 | 28.55 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |

### Placement: upper_kit

| Policy | Seeds | Rescue | Salvage | Deaths/ep | Return | Rescue per seed |
|---|---:|---:|---:|---:|---:|---|
| demo_only_long | 5 | 1.85 | 79.26 | 0.34 | 15.21 | 0.0 / 0.0 / 0.0 / 0.0 / 9.3 |
| demo_varied_long | 5 | 0.00 | 100.00 | 0.00 | 29.70 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| teacher_d_layouts | 5 | 0.00 | 99.94 | 0.00 | 29.54 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |

### Placement: upper_kit_far_patient

| Policy | Seeds | Rescue | Salvage | Deaths/ep | Return | Rescue per seed |
|---|---:|---:|---:|---:|---:|---|
| demo_only_long | 5 | 0.00 | 80.90 | 0.21 | 15.98 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| demo_varied_long | 5 | 0.00 | 100.00 | 0.00 | 29.71 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| teacher_d_layouts | 5 | 0.00 | 99.66 | 0.00 | 29.55 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |

### Placement: lower_kit_north_patient

| Policy | Seeds | Rescue | Salvage | Deaths/ep | Return | Rescue per seed |
|---|---:|---:|---:|---:|---:|---|
| demo_only_long | 5 | 0.00 | 86.98 | 0.23 | 17.06 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| demo_varied_long | 5 | 0.00 | 100.00 | 0.00 | 29.70 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| teacher_d_layouts | 5 | 0.00 | 100.00 | 0.00 | 29.63 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |

### Placement: center_kit_south_patient

| Policy | Seeds | Rescue | Salvage | Deaths/ep | Return | Rescue per seed |
|---|---:|---:|---:|---:|---:|---|
| demo_only_long | 5 | 0.42 | 77.93 | 0.27 | 15.21 | 0.0 / 0.2 / 0.0 / 1.9 / 0.0 |
| demo_varied_long | 5 | 0.00 | 100.00 | 0.00 | 29.71 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| teacher_d_layouts | 5 | 0.05 | 99.60 | 0.00 | 29.56 | 0.0 / 0.0 / 0.0 / 0.2 / 0.0 |
