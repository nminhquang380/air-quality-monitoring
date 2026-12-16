# Run summary: `results/dev`

## Config (key settings)

- scenarios train/val/test: 1000/60/40, trajectories per scenario 4
- UAVs N = 6, K_max = 5, T = 30
- model d=128 layers=4 heads=8 lr=0.0003 wd=0.05 det_thresh=0.4419
- MARL episodes 480, per update 48

## Attribution training (per epoch)

```
 epoch  train    val  focal  strength     ap     f1
     1 0.1315 0.1352 0.0201    2.2693 0.1219 0.1947
     2 0.1149 0.1247 0.0188    2.0898 0.1327 0.2170
     3 0.1110 0.1263 0.0190    2.1184 0.1394 0.2196
     4 0.1078 0.1251 0.0196    2.0835 0.1385 0.2164
     5 0.1043 0.1270 0.0194    2.1298 0.1401 0.2153
     6 0.1003 0.1219 0.0188    2.0320 0.1351 0.2046
     7 0.0965 0.1288 0.0197    2.1600 0.1232 0.1889
     8 0.0925 0.1319 0.0213    2.1907 0.1213 0.1830
     9 0.0883 0.1318 0.0202    2.2110 0.1252 0.1895
    10 0.0844 0.1271 0.0201    2.1169 0.1331 0.2000
```

## Attribution vs physics prior (validation)

| | AP | F1 | precision | recall |
|---|---|---|---|---|
| network (thr 0.442, val-selected) | 0.140 | 0.215 | 0.205 | 0.227 |
| network (thr 0.5) | | 0.213 | 0.224 | 0.202 |
| physics prior only | 0.097 | 0.178 | 0.134 | 0.266 |
| chance (base rate) | 0.044 | | | |

Temperature T = 0.188, val NLL 0.4612 -> 0.2133; strength MAE (active, s_scale units) 2.130

## Observability diagnosis (validation, re-collected)

Active sources seen by at least one delivered reading with SNR >= 2.0: 0.59 (median SNR 3.78)

| | AP network | AP prior | chance | F1 network | F1 prior |
|---|---|---|---|---|---|
| all | 0.140 | 0.097 | 0.044 | 0.215 | 0.182 |
| observable_only | 0.172 | 0.128 | 0.026 | 0.272 | 0.220 |

By mission step t:

```
 t  frac_active_observable  net_ap  prior_ap  net_ap_obs  prior_ap_obs
 2                   0.217   0.074     0.057       0.087         0.068
 4                   0.442   0.089     0.068       0.094         0.084
 6                   0.534   0.111     0.080       0.125         0.102
 8                   0.598   0.134     0.089       0.156         0.113
10                   0.633   0.161     0.103       0.194         0.132
12                   0.621   0.158     0.108       0.193         0.143
14                   0.638   0.163     0.112       0.198         0.148
16                   0.638   0.162     0.112       0.196         0.146
18                   0.632   0.155     0.111       0.188         0.147
20                   0.638   0.151     0.110       0.183         0.144
22                   0.646   0.150     0.108       0.179         0.139
24                   0.641   0.151     0.108       0.180         0.141
26                   0.635   0.158     0.108       0.194         0.141
28                   0.649   0.149     0.100       0.180         0.127
30                   0.632   0.153     0.098       0.188         0.126
```

## Stage timings (latest runs)

- 22:03:12 === stage bank finished in 270s ===
- 00:13:40 === stage dataset finished in 7826s ===
- 00:53:11 === stage train finished in 2368s ===
- 00:53:30 === stage diagnose finished in 15s ===
- 01:43:27 === stage train finished in 2753s ===
- 01:43:47 === stage diagnose finished in 15s ===
- 02:21:15 === stage train finished in 2001s ===
- 02:21:34 === stage diagnose finished in 15s ===
- 02:58:35 === stage train finished in 1988s ===
- 02:58:54 === stage diagnose finished in 15s ===

