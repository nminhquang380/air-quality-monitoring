# Run summary: `results/dev`

## Config (key settings)

- scenarios train/val/test: 400/60/40, trajectories per scenario 4
- UAVs N = 6, K_max = 5, T = 30
- model d=128 layers=4 heads=8 lr=0.0003 wd=0.05 det_thresh=0.6632
- MARL episodes 480, per update 48

## Attribution training (per epoch)

```
 epoch  train    val  focal  strength     ap     f1
     1 0.1563 0.1322 0.0198    2.2139 0.1020 0.1799
     2 0.1223 0.1271 0.0197    2.1175 0.1095 0.1877
     3 0.1159 0.1245 0.0197    2.0688 0.1194 0.1967
     4 0.1117 0.1257 0.0196    2.0968 0.1188 0.1916
     5 0.1080 0.1291 0.0198    2.1585 0.1077 0.1739
     6 0.1046 0.1273 0.0194    2.1307 0.1173 0.1870
     7 0.1008 0.1278 0.0194    2.1413 0.1174 0.1813
     8 0.0960 0.1313 0.0196    2.2081 0.1198 0.1908
     9 0.0914 0.1305 0.0199    2.1879 0.1127 0.1798
    10 0.0866 0.1319 0.0199    2.2161 0.1102 0.1758
    11 0.0823 0.1379 0.0198    2.3376 0.1127 0.1773
    12 0.0780 0.1346 0.0202    2.2643 0.1103 0.1713
    13 0.0744 0.1362 0.0207    2.2860 0.1054 0.1598
```

## Attribution vs physics prior (validation)

| | AP | F1 | precision | recall |
|---|---|---|---|---|
| network (thr 0.663, val-selected) | 0.120 | 0.191 | 0.175 | 0.209 |
| network (thr 0.5) | | 0.181 | 0.135 | 0.275 |
| physics prior only | 0.090 | 0.172 | 0.125 | 0.273 |
| chance (base rate) | 0.044 | | | |

Temperature T = 0.158, val NLL 0.5452 -> 0.3210; strength MAE (active, s_scale units) 2.208

## Observability diagnosis (validation, re-collected)

Active sources seen by at least one delivered reading with SNR >= 2.0: 0.59 (median SNR 3.78)

| | AP network | AP prior | chance | F1 network | F1 prior |
|---|---|---|---|---|---|
| all | 0.120 | 0.090 | 0.044 | 0.191 | 0.178 |
| observable_only | 0.144 | 0.117 | 0.026 | 0.236 | 0.215 |

By mission step t:

```
 t  frac_active_observable  net_ap  prior_ap  net_ap_obs  prior_ap_obs
 2                   0.217   0.073     0.057       0.058         0.069
 4                   0.442   0.089     0.068       0.099         0.085
 6                   0.534   0.101     0.080       0.115         0.102
 8                   0.598   0.107     0.089       0.120         0.114
10                   0.633   0.128     0.103       0.148         0.132
12                   0.621   0.138     0.103       0.163         0.133
14                   0.638   0.141     0.101       0.167         0.129
16                   0.638   0.132     0.099       0.155         0.125
18                   0.632   0.129     0.101       0.153         0.131
20                   0.638   0.134     0.102       0.162         0.130
22                   0.646   0.125     0.097       0.148         0.122
24                   0.641   0.133     0.101       0.161         0.128
26                   0.635   0.133     0.098       0.160         0.124
28                   0.649   0.127     0.093       0.149         0.115
30                   0.632   0.129     0.086       0.156         0.106
```

## Stage timings (latest runs)

- 11:50:53 === stage train finished in 839s ===
- 11:51:12 === stage diagnose finished in 14s ===
- 11:58:11 === stage bank finished in 117s ===
- 12:28:38 === stage dataset finished in 1825s ===
- 12:46:33 === stage train finished in 1073s ===
- 12:46:52 === stage diagnose finished in 15s ===
- 12:53:05 === stage bank finished in 115s ===
- 13:23:42 === stage dataset finished in 1835s ===
- 13:42:02 === stage train finished in 1097s ===
- 13:42:11 === stage diagnose finished in 7s ===

