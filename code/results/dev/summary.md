# Run summary: `results/dev`

## Config (key settings)

- scenarios train/val/test: 400/60/40, trajectories per scenario 4
- UAVs N = 6, K_max = 5, T = 30
- model d=128 layers=4 heads=8 lr=0.0003 wd=0.05 det_thresh=0.2206
- MARL episodes 480, per update 48

## Attribution training (per epoch)

```
 epoch  train    val  focal  strength     ap     f1
     1 0.1513 0.1312 0.0206    2.1748 0.0667 0.1090
     2 0.1225 0.1270 0.0205    2.0982 0.0693 0.1146
     3 0.1177 0.1258 0.0205    2.0797 0.0706 0.1118
     4 0.1139 0.1270 0.0205    2.1031 0.0716 0.1179
     5 0.1107 0.1271 0.0204    2.1073 0.0718 0.1125
     6 0.1064 0.1304 0.0206    2.1696 0.0706 0.1155
     7 0.1022 0.1304 0.0205    2.1724 0.0704 0.1130
     8 0.0975 0.1341 0.0206    2.2426 0.0714 0.1114
     9 0.0917 0.1341 0.0208    2.2400 0.0710 0.1177
    10 0.0860 0.1360 0.0208    2.2768 0.0695 0.1067
```

## Attribution vs physics prior (validation)

| | AP | F1 | precision | recall |
|---|---|---|---|---|
| network (thr 0.221, val-selected) | 0.072 | 0.112 | 0.102 | 0.125 |
| network (thr 0.5) | | 0.098 | 0.166 | 0.069 |
| physics prior only | 0.066 | 0.107 | 0.076 | 0.180 |
| chance (base rate) | 0.044 | | | |

Temperature T = 0.112, val NLL 0.5558 -> 0.2198; strength MAE (active, s_scale units) 2.107

## Observability diagnosis (validation, re-collected)

Active sources seen by at least one delivered reading with SNR >= 2.0: 0.30 (median SNR 0.72)

| | AP network | AP prior | chance | F1 network | F1 prior |
|---|---|---|---|---|---|
| all | 0.072 | 0.066 | 0.044 | 0.112 | 0.114 |
| observable_only | 0.088 | 0.084 | 0.013 | 0.181 | 0.172 |

By mission step t:

```
 t  frac_active_observable  net_ap  prior_ap  net_ap_obs  prior_ap_obs
 2                   0.077   0.052     0.054       0.056         0.086
 4                   0.189   0.057     0.059       0.060         0.076
 6                   0.249   0.064     0.061       0.070         0.078
 8                   0.299   0.073     0.067       0.092         0.091
10                   0.339   0.080     0.073       0.105         0.101
12                   0.333   0.082     0.074       0.107         0.099
14                   0.342   0.081     0.071       0.110         0.094
16                   0.330   0.080     0.074       0.103         0.097
18                   0.342   0.083     0.074       0.104         0.096
20                   0.354   0.081     0.073       0.103         0.095
22                   0.349   0.075     0.066       0.091         0.084
24                   0.331   0.074     0.067       0.085         0.077
26                   0.315   0.072     0.064       0.084         0.079
28                   0.311   0.071     0.066       0.081         0.083
30                   0.297   0.072     0.063       0.091         0.081
```

## Stage timings (latest runs)

- 11:06:18 === stage bank finished in 117s ===
- 11:36:52 === stage dataset finished in 1831s ===
- 11:50:53 === stage train finished in 839s ===
- 11:51:12 === stage diagnose finished in 14s ===

