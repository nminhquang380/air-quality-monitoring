# Run summary: `results/dev`

## Config (key settings)

- scenarios train/val/test: 1000/60/40, trajectories per scenario 4
- UAVs N = 6, K_max = 5, T = 30
- model d=128 layers=4 heads=8 lr=0.0003 wd=0.05 det_thresh=0.6395
- MARL episodes 480, per update 48

## Attribution training (per epoch)

```
 epoch  train    val  focal  strength     ap     f1
     1 0.1306 0.1202 0.0189    1.9960 0.1495 0.2256
     2 0.1147 0.1190 0.0184    1.9828 0.1613 0.2305
     3 0.1109 0.1183 0.0183    1.9736 0.1681 0.2367
     4 0.1080 0.1208 0.0183    2.0262 0.1723 0.2347
     5 0.1049 0.1192 0.0180    1.9995 0.1831 0.2434
     6 0.1013 0.1205 0.0180    2.0261 0.1789 0.2399
     7 0.0977 0.1219 0.0180    2.0566 0.1863 0.2436
     8 0.0939 0.1233 0.0179    2.0837 0.1855 0.2434
     9 0.0903 0.1247 0.0179    2.1144 0.1900 0.2391
    10 0.0869 0.1242 0.0180    2.1032 0.1885 0.2451
    11 0.0833 0.1265 0.0181    2.1469 0.1794 0.2358
    12 0.0803 0.1288 0.0185    2.1835 0.1713 0.2222
    13 0.0775 0.1283 0.0183    2.1781 0.1786 0.2288
    14 0.0747 0.1306 0.0191    2.2096 0.1716 0.2183
```

## Attribution vs physics prior (validation)

| | AP | F1 | precision | recall |
|---|---|---|---|---|
| network (thr 0.639, val-selected) | 0.190 | 0.239 | 0.245 | 0.234 |
| network (thr 0.5) | | 0.234 | 0.200 | 0.281 |
| physics prior only | 0.113 | 0.176 | 0.121 | 0.322 |
| chance (base rate) | 0.044 | | | |

Temperature T = 0.158, val NLL 0.4881 -> 0.2492; strength MAE (active, s_scale units) 2.114

## Observability diagnosis (validation, re-collected)

Active sources seen by at least one delivered reading with SNR >= 2.0: 0.64 (median SNR 5.50)

| | AP network | AP prior | chance | F1 network | F1 prior |
|---|---|---|---|---|---|
| all | 0.190 | 0.113 | 0.044 | 0.239 | 0.195 |
| observable_only | 0.233 | 0.145 | 0.029 | 0.292 | 0.232 |

By mission step t:

```
 t  frac_active_observable  net_ap  prior_ap  net_ap_obs  prior_ap_obs
 2                   0.262   0.094     0.056       0.129         0.063
 4                   0.487   0.133     0.070       0.175         0.085
 6                   0.580   0.153     0.083       0.190         0.104
 8                   0.633   0.169     0.092       0.205         0.115
10                   0.673   0.199     0.108       0.239         0.131
12                   0.678   0.192     0.121       0.226         0.151
14                   0.691   0.214     0.129       0.257         0.164
16                   0.698   0.211     0.133       0.251         0.169
18                   0.698   0.213     0.136       0.254         0.173
20                   0.691   0.210     0.139       0.252         0.176
22                   0.710   0.214     0.140       0.254         0.173
24                   0.698   0.219     0.142       0.265         0.177
26                   0.692   0.219     0.135       0.263         0.166
28                   0.701   0.220     0.137       0.262         0.169
30                   0.679   0.204     0.124       0.246         0.153
```

## Stage timings (latest runs)

- 02:21:34 === stage diagnose finished in 15s ===
- 02:58:35 === stage train finished in 1988s ===
- 02:58:54 === stage diagnose finished in 15s ===
- 03:49:17 === stage train finished in 2774s ===
- 03:49:36 === stage diagnose finished in 15s ===
- 04:36:21 === stage train finished in 2570s ===
- 04:36:40 === stage diagnose finished in 15s ===
- 17:03:42 === stage dataset finished in 7914s ===
- 17:49:55 === stage train finished in 2771s ===
- 17:50:14 === stage diagnose finished in 15s ===

