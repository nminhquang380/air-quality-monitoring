# Run summary: `results/full`

## Config (key settings)

- scenarios train/val/test: 2000/200/100, trajectories per scenario 4
- UAVs N = 6, K_max = 5, T = 30
- model d=128 layers=4 heads=8 lr=0.0003 wd=0.05 det_thresh=0.3878
- MARL episodes 3000, per update 48

## Attribution training (per epoch)

```
 epoch  train    val  focal  strength     ap     f1
     1 0.1262 0.1195 0.0213    1.9371 0.0925 0.1379
     2 0.1158 0.1184 0.0212    1.9199 0.0982 0.1379
     3 0.1135 0.1186 0.0211    1.9260 0.1007 0.1427
     4 0.1106 0.1198 0.0210    1.9544 0.1061 0.1457
     5 0.1068 0.1218 0.0209    1.9958 0.1071 0.1469
     6 0.1017 0.1222 0.0209    2.0051 0.1085 0.1460
     7 0.0960 0.1274 0.0208    2.1091 0.1106 0.1450
     8 0.0894 0.1264 0.0212    2.0824 0.1030 0.1368
     9 0.0831 0.1283 0.0213    2.1191 0.1071 0.1378
    10 0.0776 0.1305 0.0212    2.1634 0.1067 0.1394
    11 0.0729 0.1303 0.0218    2.1480 0.1108 0.1449
    12 0.0691 0.1299 0.0220    2.1355 0.1013 0.1339
    13 0.0658 0.1308 0.0225    2.1450 0.0986 0.1327
    14 0.0628 0.1314 0.0234    2.1382 0.0988 0.1311
    15 0.0601 0.1328 0.0244    2.1456 0.0930 0.1247
    16 0.0577 0.1329 0.0258    2.1201 0.0908 0.1261
```

## Attribution vs physics prior (validation)

| | AP | F1 | precision | recall |
|---|---|---|---|---|
| network (thr 0.388, val-selected) | 0.111 | 0.145 | 0.114 | 0.198 |
| network (thr 0.5) | | 0.143 | 0.136 | 0.150 |
| physics prior only | 0.077 | 0.118 | 0.086 | 0.187 |
| chance (base rate) | 0.048 | | | |

Temperature T = 0.168, val NLL 0.4972 -> 0.2762; strength MAE (active, s_scale units) 2.148

## Stage timings (latest runs)

- 19:11:24 === stage bank finished in 531s ===
- 21:39:26 === stage dataset finished in 8880s ===
- 06:53:21 === stage train finished in 33215s ===
- 12:01:13 === stage train finished in 2869s ===
- 13:25:46 === stage report finished in 27s ===
- 15:25:15 === stage train finished in 6279s ===

