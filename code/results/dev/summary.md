# Run summary: `results/dev`

## Config (key settings)

- scenarios train/val/test: 800/60/40, trajectories per scenario 4
- UAVs N = 6, K_max = 5, T = 30
- model d=128 layers=4 heads=8 lr=0.0003 wd=0.05 det_thresh=0.5955
- MARL episodes 480, per update 48

## Attribution training (per epoch)

```
 epoch  train    val  focal  strength     ap     f1
     1 0.1351 0.1209 0.0191    2.0074 0.1257 0.2018
     2 0.1148 0.1191 0.0188    1.9780 0.1347 0.2068
     3 0.1110 0.1186 0.0187    1.9732 0.1350 0.2117
     4 0.1077 0.1195 0.0186    1.9939 0.1426 0.2159
     5 0.1048 0.1211 0.0185    2.0285 0.1457 0.2211
     6 0.1014 0.1200 0.0187    2.0011 0.1435 0.2161
     7 0.0973 0.1236 0.0189    2.0708 0.1370 0.2080
     8 0.0928 0.1220 0.0187    2.0434 0.1384 0.2073
     9 0.0881 0.1187 0.0188    1.9756 0.1337 0.1987
    10 0.0832 0.1232 0.0189    2.0642 0.1332 0.2018
```

## Attribution vs physics prior (validation)

| | AP | F1 | precision | recall |
|---|---|---|---|---|
| network (thr 0.596, val-selected) | 0.146 | 0.221 | 0.203 | 0.242 |
| network (thr 0.5) | | 0.217 | 0.177 | 0.281 |
| physics prior only | 0.097 | 0.178 | 0.134 | 0.266 |
| chance (base rate) | 0.044 | | | |

Temperature T = 0.168, val NLL 0.5065 -> 0.2657; strength MAE (active, s_scale units) 2.029

## Observability diagnosis (validation, re-collected)

Active sources seen by at least one delivered reading with SNR >= 2.0: 0.59 (median SNR 3.78)

| | AP network | AP prior | chance | F1 network | F1 prior |
|---|---|---|---|---|---|
| all | 0.146 | 0.097 | 0.044 | 0.221 | 0.182 |
| observable_only | 0.177 | 0.128 | 0.026 | 0.273 | 0.220 |

By mission step t:

```
 t  frac_active_observable  net_ap  prior_ap  net_ap_obs  prior_ap_obs
 2                   0.217   0.081     0.057       0.073         0.068
 4                   0.442   0.101     0.068       0.111         0.084
 6                   0.534   0.129     0.080       0.150         0.102
 8                   0.598   0.141     0.089       0.163         0.113
10                   0.633   0.163     0.103       0.195         0.132
12                   0.621   0.165     0.108       0.200         0.143
14                   0.638   0.165     0.112       0.200         0.148
16                   0.638   0.167     0.112       0.203         0.146
18                   0.632   0.162     0.111       0.196         0.147
20                   0.638   0.156     0.110       0.186         0.144
22                   0.646   0.152     0.108       0.181         0.139
24                   0.641   0.158     0.108       0.188         0.141
26                   0.635   0.161     0.108       0.197         0.141
28                   0.649   0.152     0.100       0.180         0.127
30                   0.632   0.157     0.098       0.192         0.126
```

## Stage timings (latest runs)

- 15:05:06 === stage train finished in 993s ===
- 15:05:24 === stage diagnose finished in 15s ===
- 17:51:06 === stage bank finished in 117s ===
- 18:47:46 === stage dataset finished in 3398s ===
- 19:07:04 === stage train finished in 1155s ===
- 19:07:23 === stage diagnose finished in 15s ===
- 19:14:51 === stage bank finished in 205s ===
- 20:59:24 === stage dataset finished in 6271s ===
- 21:25:47 === stage train finished in 1580s ===
- 21:26:06 === stage diagnose finished in 15s ===

