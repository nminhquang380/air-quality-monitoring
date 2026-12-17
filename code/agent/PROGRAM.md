# Agent loop: make source attribution work (PROTECTED file, restored after every session)

You are one session of an automated research loop on the La Trobe GPU server (4x RTX 3090, 64 threads).
Each session: read the evidence, make ONE well-motivated change, smoke-test it, and say which pipeline stages
must be re-run. `agent/loop.sh` then runs those stages at the `dev` scale (1/5 of full), scores the result with
`agent/score.py`, commits, and starts the next session. You do not run the long stages yourself.

Working directory: `code/` of the repo (branch `agent-loop`). Paper context: `README.md`; the method is
Algorithm 1 of an IEEE IoT Journal paper on UAV-swarm source attribution (localize active pollution sources
among candidate cells from sparse, noisy UAV readings; the attribution uncertainty later drives MAPPO).

## Objective

Maximize `ap_all` = validation average precision of the calibrated presence probabilities over all
(sample, candidate) pairs, as computed by `agent/score.py`. Stop criterion (gate), all three at once:

- `ap_all >= 0.28` (dev iteration 2: 0.120; base rate 0.044). 0.28 is about what the physics prior reaches
  under the inverse crime with random trajectories (see "Reviewer check" below), i.e. the realistic ceiling
  for non-adaptive sampling; the acquisition policy (MARL) is what should go beyond it later.
- `ap_obs >= 0.35` (AP when active sources that no reading saw with SNR >= 2 are excluded)
- `ap_all >= 1.2 x ap_prior_all` (the network must add value over the physics prior alone)

## Evidence so far (full scale: 2000/200/100 scenarios, N = 6 UAVs, 8x8 = 64 candidates, K <= 5, T = 30)

- Network val AP 0.111 vs physics prior (FISTA) 0.077 vs chance 0.048. Best F1 0.145.
- Strong overfitting: train loss 0.126 -> 0.058 while val focal rises after epoch 7; best AP plateaus ~0.11.
- Observability: only 30 % of active sources are seen by any delivered reading with SNR >= 2 in the
  10-frame window (median SNR 0.76). The fraction plateaus at ~0.33 after t = 10.
- Even on observable sources AP is only 0.151 (prior 0.105, chance 0.015), so the model/features also fail.
- Sources sit at 3 m (cand_height); UAVs fly at 30-110 m; ground plumes reach flight level only far
  downwind and diluted.

## Reviewer check (done outside the loop, Dec 17; 12 dev scenarios, sticky trajectories, code of iteration 2)

Physics prior (FISTA) val AP by ground-truth generator:

| truth | AP all | AP observable |
|---|---|---|
| 3D FV solver (as in the pipeline) | 0.117 | 0.137 |
| puff operator, measured wind (inverse crime) | 0.279 | 0.362 |
| puff operator, true wind | 0.304 | 0.401 |
| puff, true wind, emission columns extended 8 frames back ("lookback") | 0.365 | 0.482 |

FV field vs puff prediction (step 20, 8 scenarios): wind direction convention is correct (correlation 0.50 at
3 m, 0.57 at 50 m, 0.75 at 90 m with the same direction; about 0 when rotated 90 or 180 deg), but the puff
peak is a median 3-4x larger than the FV peak (up to 20x). So the dominant problem is the
FV-vs-puff operator mismatch (gain and shape), not observability or wind error. Likely causes: numerical
diffusion of the coarse FV grid (50 m x 15 m cells) and the puff's urban sigmas / sigma0 / stability class.

## Ranked hypotheses (start at H7; skip ones already tested in agent/experiments.md)

- H7 Operator mismatch (highest priority). Options, try in this order:
  (a) calibrate the puff operator's free parameters (sigma0, stability class or sigma scaling, an effective
      transport height for the wind) by least squares against FV fields of TRAINING scenarios only, and use
      the calibrated operator in the prior. This mirrors calibrating a dispersion model on tracer data and is
      legitimate (no inverse crime: truth stays FV, inversion stays puff).
  (b) refine the FV truth grid (nx 40 -> 80, nz_fv 20 -> 40) if (a) shows the FV grid itself is too diffusive
      (point sources smeared over a 50 m cell); check cost of `bank`.
  (c) add emission "lookback" columns (emissions from up to 8 frames before the window) in
      `env.window_system`, which helped +0.06 AP under the inverse crime.
- H1 Source height: real urban emitters include elevated stacks (10-60 m) as well as ground sources.
  A mixture of stack heights is physically justified and should raise SNR at flight level.
- H2 Memory: presence is static over the mission but the model only sees a 10-frame window, so evidence from
  earlier readings is discarded. Accumulate evidence (cumulative prior over the whole history, longer window,
  or a recurrent/Bayesian belief update across steps).
- H3 Representation: Kriging onto a 40x40 lattice from ~20 readings per step smooths away narrow plumes.
  Add or replace with (a) reading tokens (position, time, value, sigma, wind) cross-attending to candidates, or
  (b) a physics feature per candidate such as the adjoint back-projection A^T Sigma^-1 (y - background).
- H4 Overfitting: more scenarios (n_train_scen up to 1000 at dev scale), stronger regularization, smaller
  model, or symmetry augmentation (joint rotation/reflection of positions and wind where valid).
- H5 Prior: tune FISTA mu, check the background basis is not absorbing plume signal.
- H6 Sensing geometry: lower minimum flight level (keep building clearance), more reads per step.

## Rules (violations invalidate the result; the reviewer audits every diff)

1. No information leakage: model inputs must never use ground truth (`ctrue`, `op_true`, `bank.rates`,
   `bank.active`, true wind, `snr`). `snr` and `t` are for diagnostics only.
2. No inverse crime in the main pipeline: ground truth stays from the 3D FV solver; inversion uses the puff model.
3. Do not edit `agent/score.py`, `agent/PROGRAM.md`, `agent/loop.sh`, or the labels (`presence` = active sources).
   Keep writing `val_predictions.npz` in the order of `data_val_*.npz` (see `_finalise_attr` in pipeline.py).
4. Keep realism: sensor noise, offsets, wind error, uplink and building map stay at their current or more
   realistic values. Do not shrink K_max below 3, the candidate set below 36, or the swarm above N = 6.
   Any scenario/physics change needs a one-line physical justification and a `PAPER IMPACT:` line in
   experiments.md, because the paper's system model must be updated to match.
5. Never touch `results/full/` or the test split. Selection is on validation only.
6. One change per session where possible, so its effect can be attributed. If the last change hurt
   `ap_all`, revert it (`git revert` is done by you via editing files back; the previous code is in git log).
7. Budget per iteration: dataset regeneration at dev scale costs ~30-40 min, training ~10-20 min. Prefer changes
   that reuse data ("train diagnose") when the hypothesis allows.

## What to do in this session

1. Read `agent/experiments.md` (history and scores), `agent/best.json`, `results/dev/score.json`,
   `results/dev/summary.md` and the tail of `results/dev/log.txt` if they exist.
2. Choose the next hypothesis, implement it with minimal, clean code changes in `aqm/` (and `config.py` if
   needed). Keep the existing unit tests passing.
3. Run `bash agent/smoke.sh` (pytest + a tiny end-to-end run, ~2 min). Fix any crash before finishing.
4. Write the stages to re-run into `agent/next_stages.txt`, one line, a subset of
   `bank dataset train diagnose` in that order (e.g. `train diagnose`, or `bank dataset train diagnose`
   after any change to scenarios, sensing or features). Write `NONE` only if you are stopping.
5. Append to `agent/experiments.md`:
   `## Iteration <n>: <title>` / `Hypothesis:` / `Change:` / `Expected effect:` / `PAPER IMPACT:` (or none).
   The loop appends the measured score under it.
6. Finish with a short summary. Do not commit or push; the loop does that.
