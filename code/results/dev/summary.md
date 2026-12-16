# Run summary: `results/dev`

## Config (key settings)

- scenarios train/val/test: 800/60/40, trajectories per scenario 4
- UAVs N = 6, K_max = 5, T = 30
- model d=128 layers=4 heads=8 lr=0.0003 wd=0.05 det_thresh=0.6737
- MARL episodes 480, per update 48

## Attribution training (per epoch)

```
 epoch  train    val  focal  strength     ap     f1
     1 0.1323 0.1219 0.0190    2.0288 0.1310 0.2170
     2 0.1133 0.1191 0.0187    1.9816 0.1384 0.2186
     3 0.1083 0.1227 0.0185    2.0580 0.1430 0.2249
     4 0.1037 0.1212 0.0185    2.0289 0.1499 0.2235
     5 0.0986 0.1231 0.0187    2.0635 0.1442 0.2183
     6 0.0931 0.1238 0.0186    2.0813 0.1472 0.2261
     7 0.0875 0.1254 0.0186    2.1115 0.1475 0.2229
     8 0.0818 0.1314 0.0192    2.2211 0.1455 0.2190
     9 0.0763 0.1316 0.0192    2.2256 0.1429 0.2162
```

## Attribution vs physics prior (validation)

| | AP | F1 | precision | recall |
|---|---|---|---|---|
| network (thr 0.674, val-selected) | 0.150 | 0.224 | 0.210 | 0.240 |
| network (thr 0.5) | | 0.210 | 0.161 | 0.300 |
| physics prior only | 0.097 | 0.178 | 0.134 | 0.266 |
| chance (base rate) | 0.044 | | | |

Temperature T = 0.178, val NLL 0.5056 -> 0.2887; strength MAE (active, s_scale units) 2.029

## Observability diagnosis (validation, re-collected)

Active sources seen by at least one delivered reading with SNR >= 2.0: 0.59 (median SNR 3.78)

| | AP network | AP prior | chance | F1 network | F1 prior |
|---|---|---|---|---|---|
| all | 0.150 | 0.097 | 0.044 | 0.224 | 0.182 |
| observable_only | 0.184 | 0.128 | 0.026 | 0.282 | 0.220 |

By mission step t:

```
 t  frac_active_observable  net_ap  prior_ap  net_ap_obs  prior_ap_obs
 2                   0.217   0.079     0.057       0.082         0.068
 4                   0.442   0.099     0.068       0.113         0.084
 6                   0.534   0.125     0.080       0.147         0.102
 8                   0.598   0.146     0.089       0.173         0.113
10                   0.633   0.163     0.103       0.196         0.132
12                   0.621   0.169     0.108       0.208         0.143
14                   0.638   0.177     0.112       0.218         0.148
16                   0.638   0.167     0.112       0.201         0.146
18                   0.632   0.163     0.111       0.197         0.147
20                   0.638   0.164     0.110       0.198         0.144
22                   0.646   0.167     0.108       0.201         0.139
24                   0.641   0.163     0.108       0.193         0.141
26                   0.635   0.166     0.108       0.201         0.141
28                   0.649   0.158     0.100       0.187         0.127
30                   0.632   0.164     0.098       0.200         0.126
```

## Stage timings (latest runs)

- 17:51:06 === stage bank finished in 117s ===
- 18:47:46 === stage dataset finished in 3398s ===
- 19:07:04 === stage train finished in 1155s ===
- 19:07:23 === stage diagnose finished in 15s ===
- 19:14:51 === stage bank finished in 205s ===
- 20:59:24 === stage dataset finished in 6271s ===
- 21:25:47 === stage train finished in 1580s ===
- 21:26:06 === stage diagnose finished in 15s ===
- 21:54:24 === stage train finished in 1455s ===
- 21:54:43 === stage diagnose finished in 15s ===

