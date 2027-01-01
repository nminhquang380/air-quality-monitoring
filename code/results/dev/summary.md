# Run summary: `results/dev`

## Config (key settings)

- scenarios train/val/test: 1000/60/40, trajectories per scenario 4
- UAVs N = 6, K_max = 5, T = 30
- model d=128 layers=4 heads=8 lr=0.0003 wd=0.05 det_thresh=0.6368
- MARL episodes 480, per update 48

## Attribution training (per epoch)

```
 epoch  train    val  focal  strength     ap     f1
     1 0.1311 0.1222 0.0188    2.0354 0.1638 0.2293
     2 0.1152 0.1194 0.0182    1.9963 0.1809 0.2398
     3 0.1110 0.1190 0.0185    1.9838 0.1686 0.2236
     4 0.1082 0.1202 0.0183    2.0150 0.1846 0.2488
     5 0.1051 0.1190 0.0179    1.9979 0.1995 0.2562
     6 0.1019 0.1200 0.0179    2.0171 0.2002 0.2585
     7 0.0983 0.1204 0.0178    2.0279 0.2017 0.2565
     8 0.0946 0.1203 0.0178    2.0272 0.2042 0.2585
     9 0.0911 0.1225 0.0179    2.0682 0.2001 0.2531
    10 0.0876 0.1222 0.0181    2.0593 0.1933 0.2491
    11 0.0846 0.1255 0.0182    2.1232 0.1880 0.2371
    12 0.0817 0.1281 0.0184    2.1717 0.1867 0.2324
    13 0.0789 0.1284 0.0184    2.1791 0.1866 0.2335
```

## Attribution vs physics prior (validation)

| | AP | F1 | precision | recall |
|---|---|---|---|---|
| network (thr 0.637, val-selected) | 0.204 | 0.259 | 0.290 | 0.233 |
| network (thr 0.5) | | 0.249 | 0.228 | 0.275 |
| physics prior only | 0.133 | 0.207 | 0.319 | 0.154 |
| chance (base rate) | 0.044 | | | |

Temperature T = 0.150, val NLL 0.5015 -> 0.2371; strength MAE (active, s_scale units) 2.027

## Observability diagnosis (validation, re-collected)

Active sources seen by at least one delivered reading with SNR >= 2.0: 0.64 (median SNR 5.50)

| | AP network | AP prior | chance | F1 network | F1 prior |
|---|---|---|---|---|---|
| all | 0.204 | 0.133 | 0.044 | 0.259 | 0.247 |
| observable_only | 0.253 | 0.170 | 0.029 | 0.323 | 0.305 |

By mission step t:

```
 t  frac_active_observable  net_ap  prior_ap  net_ap_obs  prior_ap_obs
 2                   0.262   0.093     0.065       0.116         0.080
 4                   0.487   0.118     0.078       0.138         0.090
 6                   0.580   0.155     0.094       0.189         0.115
 8                   0.633   0.170     0.098       0.203         0.119
10                   0.673   0.198     0.114       0.237         0.137
12                   0.678   0.209     0.123       0.252         0.149
14                   0.691   0.232     0.134       0.283         0.165
16                   0.698   0.236     0.145       0.286         0.178
18                   0.698   0.233     0.149       0.282         0.183
20                   0.691   0.231     0.160       0.282         0.201
22                   0.710   0.242     0.170       0.291         0.212
24                   0.698   0.251     0.170       0.305         0.214
26                   0.692   0.242     0.167       0.294         0.210
28                   0.701   0.235     0.167       0.282         0.207
30                   0.679   0.221     0.164       0.268         0.207
```

## Stage timings (latest runs)

- 17:50:14 === stage diagnose finished in 15s ===
- 21:34:33 === stage dataset finished in 11023s ===
- 22:20:13 === stage train finished in 2738s ===
- 22:20:32 === stage diagnose finished in 15s ===
- 02:48:49 === stage dataset finished in 11052s ===
- 03:34:38 === stage train finished in 2747s ===
- 03:34:57 === stage diagnose finished in 15s ===
- 19:01:12 === stage dataset finished in 11838s ===
- 20:26:46 === stage train finished in 5109s ===
- 20:27:00 === stage diagnose finished in 11s ===

