# Run summary: `results/full`

## Config (key settings)

- scenarios train/val/test: 2000/200/100, trajectories per scenario 4
- UAVs N = 6, K_max = 5, T = 30
- model d=128 layers=4 heads=8 lr=0.0003 wd=0.05 det_thresh=0.2027
- MARL episodes 3000, per update 48

## Attribution vs physics prior (validation)

| | AP | F1 | precision | recall |
|---|---|---|---|---|
| network (thr 0.203, val-selected) | 0.098 | 0.138 | 0.128 | 0.150 |
| network (thr 0.5) | | 0.113 | 0.207 | 0.077 |
| physics prior only | 0.077 | 0.118 | 0.086 | 0.187 |
| chance (base rate) | 0.048 | | | |

Temperature T = 0.133, val NLL 0.5403 -> 0.2190; strength MAE (active, s_scale units) 1.920

## Stage timings (latest runs)

- 19:11:24 === stage bank finished in 531s ===
- 21:39:26 === stage dataset finished in 8880s ===
- 06:53:21 === stage train finished in 33215s ===
- 12:01:13 === stage train finished in 2869s ===
- 13:25:46 === stage report finished in 27s ===

