# Run summary: `results/dev`

## Config (key settings)

- scenarios train/val/test: 400/60/40, trajectories per scenario 4
- UAVs N = 6, K_max = 5, T = 30
- model d=128 layers=4 heads=8 lr=0.0003 wd=0.05 det_thresh=0.5325
- MARL episodes 480, per update 48

## Attribution training (per epoch)

```
 epoch  train    val  focal  strength     ap     f1
     1 0.1506 0.1310 0.0194    2.2003 0.1163 0.1955
     2 0.1220 0.1269 0.0195    2.1200 0.1236 0.2001
     3 0.1152 0.1252 0.0191    2.0936 0.1285 0.2006
     4 0.1104 0.1300 0.0191    2.1911 0.1305 0.2035
     5 0.1063 0.1256 0.0190    2.1056 0.1278 0.2056
     6 0.1027 0.1295 0.0191    2.1792 0.1272 0.2050
     7 0.0984 0.1326 0.0190    2.2454 0.1296 0.2030
     8 0.0940 0.1336 0.0190    2.2681 0.1268 0.2009
     9 0.0896 0.1329 0.0189    2.2560 0.1351 0.2041
    10 0.0854 0.1350 0.0191    2.2925 0.1306 0.2036
    11 0.0812 0.1365 0.0189    2.3273 0.1352 0.2058
    12 0.0770 0.1379 0.0190    2.3548 0.1318 0.1983
    13 0.0733 0.1365 0.0197    2.3142 0.1198 0.1846
    14 0.0695 0.1396 0.0194    2.3802 0.1293 0.1935
```

## Attribution vs physics prior (validation)

| | AP | F1 | precision | recall |
|---|---|---|---|---|
| network (thr 0.532, val-selected) | 0.135 | 0.204 | 0.178 | 0.240 |
| network (thr 0.5) | | 0.203 | 0.169 | 0.253 |
| physics prior only | 0.097 | 0.178 | 0.134 | 0.266 |
| chance (base rate) | 0.044 | | | |

Temperature T = 0.168, val NLL 0.4985 -> 0.2624; strength MAE (active, s_scale units) 2.256

## Observability diagnosis (validation, re-collected)

Active sources seen by at least one delivered reading with SNR >= 2.0: 0.59 (median SNR 3.78)

| | AP network | AP prior | chance | F1 network | F1 prior |
|---|---|---|---|---|---|
| all | 0.135 | 0.097 | 0.044 | 0.204 | 0.182 |
| observable_only | 0.162 | 0.128 | 0.026 | 0.257 | 0.220 |

By mission step t:

```
 t  frac_active_observable  net_ap  prior_ap  net_ap_obs  prior_ap_obs
 2                   0.217   0.076     0.057       0.067         0.068
 4                   0.442   0.097     0.068       0.103         0.084
 6                   0.534   0.120     0.080       0.135         0.102
 8                   0.598   0.130     0.089       0.148         0.113
10                   0.633   0.149     0.103       0.179         0.132
12                   0.621   0.149     0.108       0.179         0.143
14                   0.638   0.147     0.112       0.175         0.148
16                   0.638   0.147     0.112       0.174         0.146
18                   0.632   0.148     0.111       0.177         0.147
20                   0.638   0.146     0.110       0.174         0.144
22                   0.646   0.149     0.108       0.176         0.139
24                   0.641   0.145     0.108       0.170         0.141
26                   0.635   0.148     0.108       0.177         0.141
28                   0.649   0.145     0.100       0.170         0.127
30                   0.632   0.149     0.098       0.178         0.126
```

## Stage timings (latest runs)

- 13:42:02 === stage train finished in 1097s ===
- 13:42:11 === stage diagnose finished in 7s ===
- 13:50:17 === stage bank finished in 121s ===
- 14:48:31 === stage dataset finished in 3491s ===
- 15:05:06 === stage train finished in 993s ===
- 15:05:24 === stage diagnose finished in 15s ===
- 17:51:06 === stage bank finished in 117s ===
- 18:47:46 === stage dataset finished in 3398s ===
- 19:07:04 === stage train finished in 1155s ===
- 19:07:23 === stage diagnose finished in 15s ===

