# Run summary: `results/dev`

## Config (key settings)

- scenarios train/val/test: 1000/60/40, trajectories per scenario 4
- UAVs N = 6, K_max = 5, T = 30
- model d=128 layers=4 heads=8 lr=0.0003 wd=0.05 det_thresh=0.6347
- MARL episodes 480, per update 48

## Attribution training (per epoch)

```
 epoch  train    val  focal  strength     ap     f1
     1 0.1306 0.1203 0.0188    1.9979 0.1514 0.2259
     2 0.1147 0.1191 0.0185    1.9841 0.1613 0.2324
     3 0.1109 0.1179 0.0183    1.9647 0.1707 0.2382
     4 0.1079 0.1199 0.0181    2.0124 0.1720 0.2320
     5 0.1045 0.1171 0.0180    1.9565 0.1851 0.2421
     6 0.1010 0.1197 0.0179    2.0125 0.1782 0.2391
     7 0.0974 0.1219 0.0179    2.0591 0.1865 0.2416
     8 0.0935 0.1214 0.0180    2.0445 0.1854 0.2407
     9 0.0899 0.1201 0.0179    2.0207 0.1890 0.2392
    10 0.0866 0.1227 0.0180    2.0717 0.1879 0.2455
    11 0.0833 0.1284 0.0182    2.1811 0.1824 0.2404
    12 0.0802 0.1296 0.0186    2.1986 0.1791 0.2335
    13 0.0774 0.1275 0.0183    2.1626 0.1830 0.2384
    14 0.0748 0.1292 0.0186    2.1911 0.1801 0.2375
```

## Attribution vs physics prior (validation)

| | AP | F1 | precision | recall |
|---|---|---|---|---|
| network (thr 0.635, val-selected) | 0.189 | 0.239 | 0.239 | 0.239 |
| network (thr 0.5) | | 0.233 | 0.196 | 0.288 |
| physics prior only | 0.114 | 0.177 | 0.122 | 0.323 |
| chance (base rate) | 0.044 | | | |

Temperature T = 0.168, val NLL 0.4849 -> 0.2535; strength MAE (active, s_scale units) 2.021

## Observability diagnosis (validation, re-collected)

Active sources seen by at least one delivered reading with SNR >= 2.0: 0.64 (median SNR 5.50)

| | AP network | AP prior | chance | F1 network | F1 prior |
|---|---|---|---|---|---|
| all | 0.189 | 0.114 | 0.044 | 0.239 | 0.196 |
| observable_only | 0.231 | 0.147 | 0.029 | 0.295 | 0.233 |

By mission step t:

```
 t  frac_active_observable  net_ap  prior_ap  net_ap_obs  prior_ap_obs
 2                   0.262   0.093     0.056       0.123         0.063
 4                   0.487   0.129     0.070       0.167         0.085
 6                   0.580   0.152     0.083       0.185         0.104
 8                   0.633   0.163     0.092       0.192         0.115
10                   0.673   0.191     0.108       0.227         0.131
12                   0.678   0.188     0.121       0.221         0.151
14                   0.691   0.209     0.129       0.251         0.164
16                   0.698   0.204     0.133       0.243         0.169
18                   0.698   0.213     0.136       0.255         0.173
20                   0.691   0.213     0.139       0.256         0.176
22                   0.710   0.215     0.141       0.256         0.176
24                   0.698   0.223     0.146       0.268         0.183
26                   0.692   0.226     0.140       0.272         0.173
28                   0.701   0.221     0.137       0.263         0.170
30                   0.679   0.206     0.125       0.248         0.156
```

## Stage timings (latest runs)

- 04:36:40 === stage diagnose finished in 15s ===
- 17:03:42 === stage dataset finished in 7914s ===
- 17:49:55 === stage train finished in 2771s ===
- 17:50:14 === stage diagnose finished in 15s ===
- 21:34:33 === stage dataset finished in 11023s ===
- 22:20:13 === stage train finished in 2738s ===
- 22:20:32 === stage diagnose finished in 15s ===
- 02:48:49 === stage dataset finished in 11052s ===
- 03:34:38 === stage train finished in 2747s ===
- 03:34:57 === stage diagnose finished in 15s ===

