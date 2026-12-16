# `code/` — simulation, attribution model and MAPPO for the IoTJ paper

## TL;DR

```bash
cd code
./run_all.sh selftest          # ~2 min: unit tests + every self-test + 1-min end-to-end smoke run
./run_all.sh quick             # ~10-15 min on 2 cores: whole pipeline at small scale
VENV=1 ./run_all.sh full       # server: paper-scale pipeline (creates .venv, uses all cores + GPU)
```

Each mode writes `results/<mode>/run_all.log`. After every pipeline run, `run_all.sh` collects
all outputs that exist into `results/<mode>/summary.md` (+ `summary_all.csv`): attribution AP/F1
against the physics prior, the per-epoch training history, MAPPO returns, and the per-policy
evaluation table (`summary.csv`). `./run_all.sh summary full` rebuilds it without running anything.
`STAGES="report" ./run_all.sh full` re-scores an existing `attr.pt` without retraining.
Small result files (logs, csv, json, md, png) are git-tracked so they can be pushed for review;
banks, datasets and checkpoints (`*.npz`, `*.pt`) are ignored. **`quick` is a smoke
test of the machinery, not a source of paper numbers**: the model trains for a few
epochs on a few hundred samples and MAPPO for 60 episodes.

Useful options: `SETS="marl.episodes=500 chan.D_bits=1e6" ./run_all.sh quick`,
`STAGES="marl evaluate" ./run_all.sh full` (re-run only some stages),
`WORKERS=32`, `OUT=results/exp1`.

## What the pipeline does (Algorithm 1 of the paper)

| Stage | Module | What | Paper |
|---|---|---|---|
| `bank` | `scenario.py`, `fv3d.py` | Ground-truth scenarios with the 3D finite-volume solver (sheared wind, K_z(z), deposition, inflow background); stored once, sampled many times. Parallel over `WORKERS`. | Sec. III-A, V-A |
| `dataset` | `env.py`, `sensing.py`, `channel.py`, `interp.py`, `prior.py` | Randomized UAV trajectories → low-cost readings (gain/drift/heteroscedastic noise, path averaging) → cellular uplink (map-based LoS on a 2.5D building map, shadowing, FIFO buffer, AoI) → Kriging field/variance per frame → physics prior (Eq. 19, Gaussian-puff operator ≠ FV truth). Sharded, parallel. | III-B, III-C, IV-B |
| `train` | `model.py` | Wind-biased attention attribution net: localization + physics-residual strength heads; focal + MAE + sparsity + TV loss; temperature scaling. | IV-B, IV-C |
| `marl` | `marl.py` | MAPPO (shared actor, central critic), reward = entropy reduction of calibrated presence; trained twice: comm-aware and comm-agnostic. | IV-D |
| `evaluate` | `pipeline.py` | Policies {lawnmower, random, greedy, mappo_comm, mappo_nocomm} on test scenarios with the uplink on: OSPA, T_id, precision/recall, strength error, CRB efficiency, physics-prior-only OSPA, delivered ratio, mean altitude. | V |

Configuration: `aqm/config.py` (`quick` and `full` presets; any field overridable with `--set`).

## Other scripts (real-data anchoring, P2)

| Script | Purpose |
|---|---|
| `experiments/fit_lowcost.py` | fit the sensor model to co-location CSV (EPA PurpleAir/FRM, doi:10.23719/1522388) |
| `experiments/rotorwash_window.py` | choose T_a from body/boom series (EPA rotor-wash data, doi:10.23719/1530478) |
| `experiments/tracer_validation.py` | validate the inversion operator on tracer field data (Kincaid, Prairie Grass, ...) |
| `experiments/p2_altitude_mismatch.py` | 3D vs 2D operator, offsets on/off, inverse-crime bound |
| `experiments/crb_demo.py` | CRB vs altitude, variance vs mismatch bias |

All have a `--synthetic`/`--demo` mode, which `run_all.sh selftest` runs.

## Server notes (aiotcentre-02)

* Environment: `bash setup_conda.sh` once (conda env `aqm`), then `conda activate aqm`.
  Alternatively `VENV=1 ./run_all.sh ...` uses a plain venv. The default PyPI `torch` wheel ships CUDA and works on the 3090s.
* Runtime is dominated by `dataset` (parallel, ~ cores) and `marl` (sequential rollouts; one GPU is enough).
  Rough order for `full`: bank minutes, dataset 1-3 h, train < 1 h, marl several hours, evaluate ~1 h.
* Run inside `tmux`/`screen`; stages can be resumed with `STAGES=...`.

## Known limitations

* Uniform vertical grid in `fv3d.py`: near-ground values (stations, breathing height) are coarse.
* MARL rollouts are sequential; vectorized environments are the next speed-up.
* Physics prior `fista` omits the temporal-TV term of Eq. (19); `--set model.prior=cvx` uses the exact program (slower).

## Agent loop (automated improvement of the attribution model)

`bash agent/loop.sh 12 20` (inside `tmux`, from `code/`) alternates a headless Claude Code session, which
makes one change following `agent/PROGRAM.md`, with a dev-scale run of the stages it asks for, scored by the
independent `agent/score.py`. Every iteration is logged in `agent/experiments.md`, committed and pushed to the
branch `agent-loop`. It stops when the gate in `PROGRAM.md` passes, or after 12 iterations / 20 hours.
