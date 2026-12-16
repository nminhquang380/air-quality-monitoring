# Run summary: `results/dev`

## Config (key settings)

- scenarios train/val/test: 1000/60/40, trajectories per scenario 4
- UAVs N = 6, K_max = 5, T = 30
- model d=128 layers=4 heads=8 lr=0.0003 wd=0.05 det_thresh=0.6219
- MARL episodes 480, per update 48

## Attribution training (per epoch)

```
 epoch  train    val  focal  strength     ap     f1
     1 0.1302 0.1217 0.0190    2.0233 0.1319 0.2152
     2 0.1132 0.1193 0.0186    1.9888 0.1431 0.2215
     3 0.1084 0.1189 0.0184    1.9865 0.1438 0.2267
     4 0.1039 0.1185 0.0182    1.9813 0.1523 0.2312
     5 0.0986 0.1207 0.0182    2.0264 0.1503 0.2326
     6 0.0926 0.1238 0.0184    2.0856 0.1519 0.2261
     7 0.0865 0.1217 0.0184    2.0442 0.1543 0.2262
     8 0.0809 0.1275 0.0191    2.1466 0.1461 0.2129
     9 0.0756 0.1260 0.0192    2.1155 0.1504 0.2123
    10 0.0708 0.1256 0.0192    2.1058 0.1430 0.2045
    11 0.0668 0.1265 0.0195    2.1177 0.1373 0.1971
    12 0.0633 0.1254 0.0206    2.0727 0.1369 0.1945
```

## Attribution vs physics prior (validation)

| | AP | F1 | precision | recall |
|---|---|---|---|---|
| network (thr 0.622, val-selected) | 0.154 | 0.226 | 0.217 | 0.236 |
| network (thr 0.5) | | 0.219 | 0.179 | 0.281 |
| physics prior only | 0.097 | 0.178 | 0.134 | 0.266 |
| chance (base rate) | 0.044 | | | |

Temperature T = 0.188, val NLL 0.4755 -> 0.2677; strength MAE (active, s_scale units) 2.044

## Observability diagnosis (validation, re-collected)

Active sources seen by at least one delivered reading with SNR >= 2.0: 0.59 (median SNR 3.78)

| | AP network | AP prior | chance | F1 network | F1 prior |
|---|---|---|---|---|---|
| all | 0.154 | 0.097 | 0.044 | 0.226 | 0.182 |
| observable_only | 0.187 | 0.128 | 0.026 | 0.284 | 0.220 |

By mission step t:

```
 t  frac_active_observable  net_ap  prior_ap  net_ap_obs  prior_ap_obs
 2                   0.217   0.094     0.057       0.123         0.068
 4                   0.442   0.103     0.068       0.115         0.084
 6                   0.534   0.129     0.080       0.150         0.102
 8                   0.598   0.144     0.089       0.168         0.113
10                   0.633   0.168     0.103       0.199         0.132
12                   0.621   0.171     0.108       0.206         0.143
14                   0.638   0.180     0.112       0.219         0.148
16                   0.638   0.176     0.112       0.213         0.146
18                   0.632   0.169     0.111       0.204         0.147
20                   0.638   0.163     0.110       0.195         0.144
22                   0.646   0.155     0.108       0.182         0.139
24                   0.641   0.162     0.108       0.191         0.141
26                   0.635   0.171     0.108       0.203         0.141
28                   0.649   0.170     0.100       0.201         0.127
30                   0.632   0.174     0.098       0.213         0.126
```

## Stage timings (latest runs)

- 19:14:51 === stage bank finished in 205s ===
- 20:59:24 === stage dataset finished in 6271s ===
- 21:25:47 === stage train finished in 1580s ===
- 21:26:06 === stage diagnose finished in 15s ===
- 21:54:24 === stage train finished in 1455s ===
- 21:54:43 === stage diagnose finished in 15s ===
- 22:03:12 === stage bank finished in 270s ===
- 00:13:40 === stage dataset finished in 7826s ===
- 00:53:11 === stage train finished in 2368s ===
- 00:53:30 === stage diagnose finished in 15s ===

