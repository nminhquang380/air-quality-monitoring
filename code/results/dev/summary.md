# Run summary: `results/dev`

## Config (key settings)

- scenarios train/val/test: 1000/60/40, trajectories per scenario 4
- UAVs N = 6, K_max = 5, T = 30
- model d=128 layers=4 heads=8 lr=0.0003 wd=0.05 det_thresh=0.6502
- MARL episodes 480, per update 48

## Attribution training (per epoch)

```
 epoch  train    val  focal  strength     ap     f1
     1 0.1332 0.1236 0.0190    2.0598 0.1250 0.2080
     2 0.1159 0.1188 0.0187    1.9741 0.1353 0.2190
     3 0.1116 0.1186 0.0186    1.9754 0.1432 0.2272
     4 0.1085 0.1179 0.0184    1.9651 0.1481 0.2288
     5 0.1055 0.1191 0.0182    1.9934 0.1566 0.2308
     6 0.1022 0.1238 0.0181    2.0914 0.1540 0.2277
     7 0.0987 0.1202 0.0180    2.0201 0.1585 0.2310
     8 0.0953 0.1196 0.0181    2.0057 0.1629 0.2353
     9 0.0919 0.1217 0.0184    2.0425 0.1571 0.2305
    10 0.0885 0.1200 0.0183    2.0102 0.1530 0.2242
    11 0.0855 0.1257 0.0185    2.1214 0.1593 0.2281
    12 0.0823 0.1273 0.0185    2.1535 0.1523 0.2169
    13 0.0795 0.1262 0.0186    2.1313 0.1494 0.2113
```

## Attribution vs physics prior (validation)

| | AP | F1 | precision | recall |
|---|---|---|---|---|
| network (thr 0.650, val-selected) | 0.163 | 0.235 | 0.245 | 0.226 |
| network (thr 0.5) | | 0.229 | 0.198 | 0.273 |
| physics prior only | 0.097 | 0.178 | 0.134 | 0.266 |
| chance (base rate) | 0.044 | | | |

Temperature T = 0.150, val NLL 0.4940 -> 0.2487; strength MAE (active, s_scale units) 2.006

## Observability diagnosis (validation, re-collected)

Active sources seen by at least one delivered reading with SNR >= 2.0: 0.59 (median SNR 3.78)

| | AP network | AP prior | chance | F1 network | F1 prior |
|---|---|---|---|---|---|
| all | 0.163 | 0.097 | 0.044 | 0.235 | 0.182 |
| observable_only | 0.203 | 0.128 | 0.026 | 0.297 | 0.220 |

By mission step t:

```
 t  frac_active_observable  net_ap  prior_ap  net_ap_obs  prior_ap_obs
 2                   0.217   0.088     0.057       0.105         0.068
 4                   0.442   0.112     0.068       0.136         0.084
 6                   0.534   0.138     0.080       0.166         0.102
 8                   0.598   0.157     0.089       0.189         0.113
10                   0.633   0.178     0.103       0.216         0.132
12                   0.621   0.185     0.108       0.230         0.143
14                   0.638   0.194     0.112       0.243         0.148
16                   0.638   0.186     0.112       0.231         0.146
18                   0.632   0.182     0.111       0.225         0.147
20                   0.638   0.179     0.110       0.220         0.144
22                   0.646   0.173     0.108       0.211         0.139
24                   0.641   0.175     0.108       0.211         0.141
26                   0.635   0.176     0.108       0.215         0.141
28                   0.649   0.168     0.100       0.201         0.127
30                   0.632   0.176     0.098       0.219         0.126
```

## Stage timings (latest runs)

- 01:43:27 === stage train finished in 2753s ===
- 01:43:47 === stage diagnose finished in 15s ===
- 02:21:15 === stage train finished in 2001s ===
- 02:21:34 === stage diagnose finished in 15s ===
- 02:58:35 === stage train finished in 1988s ===
- 02:58:54 === stage diagnose finished in 15s ===
- 03:49:17 === stage train finished in 2774s ===
- 03:49:36 === stage diagnose finished in 15s ===
- 04:36:21 === stage train finished in 2570s ===
- 04:36:40 === stage diagnose finished in 15s ===

