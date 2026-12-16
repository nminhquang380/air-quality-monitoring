# Run summary: `results/dev`

## Config (key settings)

- scenarios train/val/test: 400/60/40, trajectories per scenario 4
- UAVs N = 6, K_max = 5, T = 30
- model d=128 layers=4 heads=8 lr=0.0003 wd=0.05 det_thresh=0.5836
- MARL episodes 480, per update 48

## Attribution training (per epoch)

```
 epoch  train    val  focal  strength     ap     f1
     1 0.1528 0.1326 0.0197    2.2252 0.1047 0.1851
     2 0.1214 0.1263 0.0196    2.1024 0.1130 0.1925
     3 0.1149 0.1251 0.0195    2.0855 0.1174 0.1959
     4 0.1107 0.1249 0.0194    2.0826 0.1196 0.1974
     5 0.1066 0.1284 0.0196    2.1501 0.1135 0.1866
     6 0.1026 0.1258 0.0193    2.1051 0.1213 0.1957
     7 0.0977 0.1277 0.0193    2.1401 0.1221 0.1947
     8 0.0931 0.1312 0.0194    2.2106 0.1195 0.1899
     9 0.0877 0.1329 0.0196    2.2392 0.1126 0.1747
    10 0.0829 0.1331 0.0196    2.2448 0.1153 0.1812
    11 0.0786 0.1342 0.0199    2.2608 0.1123 0.1714
    12 0.0749 0.1304 0.0198    2.1870 0.1083 0.1681
```

## Attribution vs physics prior (validation)

| | AP | F1 | precision | recall |
|---|---|---|---|---|
| network (thr 0.584, val-selected) | 0.122 | 0.195 | 0.185 | 0.205 |
| network (thr 0.5) | | 0.191 | 0.161 | 0.233 |
| physics prior only | 0.097 | 0.178 | 0.134 | 0.266 |
| chance (base rate) | 0.044 | | | |

Temperature T = 0.150, val NLL 0.5322 -> 0.2772; strength MAE (active, s_scale units) 2.140

## Observability diagnosis (validation, re-collected)

Active sources seen by at least one delivered reading with SNR >= 2.0: 0.59 (median SNR 3.78)

| | AP network | AP prior | chance | F1 network | F1 prior |
|---|---|---|---|---|---|
| all | 0.122 | 0.097 | 0.044 | 0.195 | 0.182 |
| observable_only | 0.144 | 0.128 | 0.026 | 0.243 | 0.220 |

By mission step t:

```
 t  frac_active_observable  net_ap  prior_ap  net_ap_obs  prior_ap_obs
 2                   0.217   0.075     0.057       0.052         0.068
 4                   0.442   0.091     0.068       0.088         0.084
 6                   0.534   0.107     0.080       0.114         0.102
 8                   0.598   0.115     0.089       0.124         0.113
10                   0.633   0.133     0.103       0.157         0.132
12                   0.621   0.135     0.108       0.161         0.143
14                   0.638   0.141     0.112       0.168         0.148
16                   0.638   0.134     0.112       0.157         0.146
18                   0.632   0.130     0.111       0.154         0.147
20                   0.638   0.133     0.110       0.159         0.144
22                   0.646   0.125     0.108       0.148         0.139
24                   0.641   0.132     0.108       0.158         0.141
26                   0.635   0.139     0.108       0.170         0.141
28                   0.649   0.133     0.100       0.159         0.127
30                   0.632   0.134     0.098       0.163         0.126
```

## Stage timings (latest runs)

- 12:46:33 === stage train finished in 1073s ===
- 12:46:52 === stage diagnose finished in 15s ===
- 12:53:05 === stage bank finished in 115s ===
- 13:23:42 === stage dataset finished in 1835s ===
- 13:42:02 === stage train finished in 1097s ===
- 13:42:11 === stage diagnose finished in 7s ===
- 13:50:17 === stage bank finished in 121s ===
- 14:48:31 === stage dataset finished in 3491s ===
- 15:05:06 === stage train finished in 993s ===
- 15:05:24 === stage diagnose finished in 15s ===

