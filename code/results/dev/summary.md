# Run summary: `results/dev`

## Config (key settings)

- scenarios train/val/test: 1000/60/40, trajectories per scenario 4
- UAVs N = 6, K_max = 5, T = 30
- model d=128 layers=4 heads=8 lr=0.0003 wd=0.05 det_thresh=0.6232
- MARL episodes 480, per update 48

## Attribution training (per epoch)

```
 epoch  train    val  focal  strength     ap     f1
     1 0.1316 0.1215 0.0189    2.0214 0.1300 0.2132
     2 0.1145 0.1185 0.0186    1.9705 0.1401 0.2229
     3 0.1100 0.1189 0.0185    1.9820 0.1463 0.2289
     4 0.1064 0.1184 0.0186    1.9729 0.1479 0.2274
     5 0.1024 0.1195 0.0183    1.9991 0.1502 0.2317
     6 0.0979 0.1237 0.0184    2.0828 0.1528 0.2319
     7 0.0932 0.1236 0.0183    2.0824 0.1535 0.2219
     8 0.0884 0.1259 0.0186    2.1245 0.1526 0.2268
     9 0.0840 0.1268 0.0187    2.1417 0.1586 0.2269
    10 0.0798 0.1284 0.0188    2.1687 0.1515 0.2188
    11 0.0761 0.1304 0.0191    2.2046 0.1467 0.2104
    12 0.0728 0.1307 0.0190    2.2099 0.1381 0.1965
    13 0.0697 0.1314 0.0195    2.2143 0.1416 0.2053
    14 0.0670 0.1321 0.0196    2.2281 0.1334 0.1918
```

## Attribution vs physics prior (validation)

| | AP | F1 | precision | recall |
|---|---|---|---|---|
| network (thr 0.623, val-selected) | 0.159 | 0.227 | 0.235 | 0.219 |
| network (thr 0.5) | | 0.225 | 0.197 | 0.264 |
| physics prior only | 0.097 | 0.178 | 0.134 | 0.266 |
| chance (base rate) | 0.044 | | | |

Temperature T = 0.168, val NLL 0.4680 -> 0.2476; strength MAE (active, s_scale units) 2.142

## Observability diagnosis (validation, re-collected)

Active sources seen by at least one delivered reading with SNR >= 2.0: 0.59 (median SNR 3.78)

| | AP network | AP prior | chance | F1 network | F1 prior |
|---|---|---|---|---|---|
| all | 0.159 | 0.097 | 0.044 | 0.227 | 0.182 |
| observable_only | 0.196 | 0.128 | 0.026 | 0.288 | 0.220 |

By mission step t:

```
 t  frac_active_observable  net_ap  prior_ap  net_ap_obs  prior_ap_obs
 2                   0.217   0.092     0.057       0.100         0.068
 4                   0.442   0.112     0.068       0.134         0.084
 6                   0.534   0.137     0.080       0.164         0.102
 8                   0.598   0.152     0.089       0.183         0.113
10                   0.633   0.171     0.103       0.208         0.132
12                   0.621   0.174     0.108       0.215         0.143
14                   0.638   0.189     0.112       0.237         0.148
16                   0.638   0.177     0.112       0.220         0.146
18                   0.632   0.171     0.111       0.210         0.147
20                   0.638   0.172     0.110       0.212         0.144
22                   0.646   0.164     0.108       0.199         0.139
24                   0.641   0.168     0.108       0.202         0.141
26                   0.635   0.171     0.108       0.206         0.141
28                   0.649   0.166     0.100       0.197         0.127
30                   0.632   0.177     0.098       0.218         0.126
```

## Stage timings (latest runs)

- 00:53:11 === stage train finished in 2368s ===
- 00:53:30 === stage diagnose finished in 15s ===
- 01:43:27 === stage train finished in 2753s ===
- 01:43:47 === stage diagnose finished in 15s ===
- 02:21:15 === stage train finished in 2001s ===
- 02:21:34 === stage diagnose finished in 15s ===
- 02:58:35 === stage train finished in 1988s ===
- 02:58:54 === stage diagnose finished in 15s ===
- 03:49:17 === stage train finished in 2774s ===
- 03:49:36 === stage diagnose finished in 15s ===

