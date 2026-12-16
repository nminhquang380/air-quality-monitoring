# Run summary: `results/dev`

## Config (key settings)

- scenarios train/val/test: 400/60/40, trajectories per scenario 4
- UAVs N = 6, K_max = 5, T = 30
- model d=128 layers=4 heads=8 lr=0.0003 wd=0.05 det_thresh=0.2551
- MARL episodes 480, per update 48

## Attribution training (per epoch)

```
 epoch  train    val  focal  strength     ap     f1
     1 0.1482 0.1272 0.0204    2.0990 0.0752 0.1270
     2 0.1220 0.1253 0.0203    2.0683 0.0790 0.1407
     3 0.1179 0.1255 0.0202    2.0777 0.0809 0.1430
     4 0.1158 0.1269 0.0204    2.1026 0.0787 0.1430
     5 0.1135 0.1285 0.0204    2.1348 0.0780 0.1355
     6 0.1112 0.1290 0.0203    2.1477 0.0828 0.1422
     7 0.1085 0.1291 0.0203    2.1506 0.0806 0.1365
     8 0.1053 0.1307 0.0203    2.1810 0.0849 0.1424
     9 0.1015 0.1306 0.0204    2.1783 0.0823 0.1372
    10 0.0970 0.1326 0.0204    2.2197 0.0824 0.1372
    11 0.0914 0.1364 0.0204    2.2926 0.0796 0.1302
    12 0.0854 0.1365 0.0205    2.2944 0.0792 0.1311
    13 0.0797 0.1380 0.0206    2.3202 0.0788 0.1313
```

## Attribution vs physics prior (validation)

| | AP | F1 | precision | recall |
|---|---|---|---|---|
| network (thr 0.255, val-selected) | 0.085 | 0.142 | 0.130 | 0.157 |
| network (thr 0.5) | | 0.130 | 0.189 | 0.099 |
| physics prior only | 0.071 | 0.122 | 0.085 | 0.213 |
| chance (base rate) | 0.044 | | | |

Temperature T = 0.141, val NLL 0.5263 -> 0.2223; strength MAE (active, s_scale units) 2.181

## Observability diagnosis (validation, re-collected)

Active sources seen by at least one delivered reading with SNR >= 2.0: 0.32 (median SNR 0.84)

| | AP network | AP prior | chance | F1 network | F1 prior |
|---|---|---|---|---|---|
| all | 0.085 | 0.071 | 0.044 | 0.142 | 0.133 |
| observable_only | 0.101 | 0.092 | 0.015 | 0.210 | 0.186 |

By mission step t:

```
 t  frac_active_observable  net_ap  prior_ap  net_ap_obs  prior_ap_obs
 2                   0.090   0.059     0.056       0.043         0.058
 4                   0.210   0.063     0.059       0.054         0.063
 6                   0.268   0.069     0.063       0.071         0.075
 8                   0.320   0.076     0.070       0.081         0.088
10                   0.364   0.087     0.077       0.102         0.103
12                   0.351   0.090     0.077       0.102         0.096
14                   0.371   0.095     0.078       0.115         0.099
16                   0.362   0.092     0.078       0.114         0.100
18                   0.371   0.092     0.078       0.114         0.100
20                   0.377   0.095     0.079       0.125         0.102
22                   0.376   0.089     0.071       0.114         0.093
24                   0.346   0.095     0.075       0.125         0.100
26                   0.337   0.095     0.075       0.120         0.100
28                   0.339   0.096     0.079       0.121         0.103
30                   0.333   0.103     0.074       0.158         0.106
```

## Stage timings (latest runs)

- 11:06:18 === stage bank finished in 117s ===
- 11:36:52 === stage dataset finished in 1831s ===
- 11:50:53 === stage train finished in 839s ===
- 11:51:12 === stage diagnose finished in 14s ===
- 11:58:11 === stage bank finished in 117s ===
- 12:28:38 === stage dataset finished in 1825s ===
- 12:46:33 === stage train finished in 1073s ===
- 12:46:52 === stage diagnose finished in 15s ===

