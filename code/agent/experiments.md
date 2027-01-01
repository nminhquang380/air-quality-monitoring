## Iteration 0: baseline at dev scale (code as of d36642f)
Result: ap_all 0.072, ap_prior_all 0.065, ratio_vs_prior 1.100, ap_obs 0.088, ap_prior_obs 0.083, frac_observable 0.297, f1_all 0.113, gate_passed False

## Iteration 1: elevated stacks (H1)
Hypothesis: with all sources at 3 m only ~30% of active sources are seen at SNR>=2 by UAVs flying at 30-110 m; real urban emitters include stacks (10-60 m), which put plume at flight level.
Change: `candidates()` now gives each candidate site a fixed height (seeded, scenario-independent): 50% ground (3 m), 50% stacks uniform 15-60 m (`domain.stack_frac/stack_h_min/stack_h_max`). Truth (FV solver) and the puff operator both take height from the candidate list (inventory-known site heights), so no leakage and no inverse crime. Needs bank/dataset regeneration.
Expected effect: higher frac_observable (0.30 -> 0.5+), so ap_obs and ap_all rise.
PAPER IMPACT: system model must state that candidate sites have known heights, a mix of ground (3 m) and stack (15-60 m) emitters, instead of all sources at 3 m.

Result: ap_all 0.085, ap_prior_all 0.072, ratio_vs_prior 1.181, ap_obs 0.101, ap_prior_obs 0.091, frac_observable 0.321, f1_all 0.142, gate_passed False


## Iteration 2: stronger emitters (observability)
Hypothesis: the bottleneck is observability, not the model. Stacks (iter 1) barely moved frac_observable (0.30 -> 0.32). With rates 0.2-1 g/s, the plume excess at flight level is a few ug/m3, comparable to sensor noise (sigma0 = 2) and offsets (std 1), so SNR < 2 for most sources regardless of geometry or model.
Change: scen.rate_min/rate_max 2e5/1e6 -> 1e6/5e6 ug/s (1-5 g/s, typical of industrial point sources). model.s_scale 1e5 -> 5e5 so the strength unit matches; detection thresholds already scale with rate_min. Noise, offsets, wind error, uplink, K_max, N and candidate set unchanged. Needs bank/dataset regeneration.
Expected effect: frac_observable 0.32 -> 0.6+, ap_obs and ap_all rise substantially. If the gain is small, the remaining problem is model/representation (H3) or memory (H2).
PAPER IMPACT: system model must give source emission rates of 1-5 g/s (instead of 0.2-1 g/s) and strength normalisation 5e5 ug/s.
Result: ap_all 0.120, ap_prior_all 0.091, ratio_vs_prior 1.321, ap_obs 0.144, ap_prior_obs 0.117, frac_observable 0.586, f1_all 0.191, gate_passed False

## Iteration 3: memory in the physics prior (H2)
Hypothesis: presence is static over the mission, but the prior (the strongest candidate feature) only uses readings from the last 10 frames; earlier evidence is discarded. Pooling evidence over time should help.
Change: env.features() fits the FISTA group-sparse prior over a history of model.prior_span x window = 20 frames (new config field, default 2) and passes the last 10 columns (same shape (Nc, W)) to the network. The group lasso couples frames per candidate, so older readings contribute. Kriging frames, window and labels are unchanged; only delivered readings and measured wind are used (no leakage). Dataset must be regenerated (prior is stored in it); it will take longer because operator rows over 20 frames are needed.
Expected effect: ap_prior and ap_all rise, especially at later t; ap_obs towards 0.2. If the gain is small, next try H3 (adjoint back-projection feature or reading tokens).
PAPER IMPACT: Algorithm 1 prior step should invert over a sliding history of 2 x L_w frames and output the last L_w frames.

Result: ap_all 0.122, ap_prior_all 0.097, ratio_vs_prior 1.264, ap_obs 0.144, ap_prior_obs 0.128, frac_observable 0.586, f1_all 0.195, gate_passed False


## Iteration 4: adjoint back-projection feature (H3b)
Hypothesis: the network sees the evidence only through a smoothed Kriging lattice plus the FISTA prior (a sparse, shrunk estimate that zeroes weak sources). A per-candidate matched-filter statistic keeps weak but consistent evidence that the group-lasso thresholds away, and should raise AP at moderate SNR.
Change: fista_prior(return_adj=True) also returns z = (A^T Sigma^-1 P (y - bg)) / sqrt(diag(A^T Sigma^-1 P A)), where P projects out the background/offset nuisance (the same profiled M as the prior), computed over the 20-frame history. The last W columns, compressed with asinh(z/3), are appended to the prior array (Nc, 2W) and fed to the candidate queries (cand_in input 32+2W). The prior itself and its scoring (columns [:W]) are unchanged. Flag model.adjoint (default True). Only delivered readings and measured wind are used (no leakage). Dataset must be regenerated.
Expected effect: ap_all 0.12 -> 0.16+, ap_obs 0.14 -> 0.2; ratio vs prior stays above 1.2. If small, next is reading tokens (H3a) or symmetry augmentation (H4).
PAPER IMPACT: Algorithm 1 should add a matched-filter (adjoint back-projection, SNR-normalised) feature per candidate as an extra input to the candidate queries.
Result: ap_all 0.135, ap_prior_all 0.097, ratio_vs_prior 1.399, ap_obs 0.162, ap_prior_obs 0.128, frac_observable 0.586, f1_all 0.204, gate_passed False


## Iteration 5: more training scenarios (H4)
Hypothesis: the network overfits (train loss falls 0.15 -> 0.07 while val AP plateaus ~0.13); with only 400 training scenarios the static labels are memorised. The 24000 samples are time steps of the same 400 scenarios, so more distinct scenarios is the real lever.
Change: dev preset n_train_scen 400 -> 800 (val/test unchanged, physics and model unchanged). Needs bank/dataset regeneration (~1.5-2 h) and a longer train stage.
Expected effect: ap_all 0.135 -> 0.16+, with a smaller train/val gap. If gain is small, next is reading tokens (H3a) or H0 sanity check of the prior under the inverse crime.
PAPER IMPACT: none (full preset already uses 2000 scenarios).
Result: ap_all 0.146, ap_prior_all 0.097, ratio_vs_prior 1.509, ap_obs 0.177, ap_prior_obs 0.128, frac_observable 0.586, f1_all 0.221, gate_passed False


## Iteration 6: candidate self-attention (explaining away)
Hypothesis: candidate queries are decoded independently from the tokens, so the network cannot do explaining-away (a strong upwind source accounts for readings that make downwind neighbours look active) or enforce K<=5 sparsity jointly. Cheap structural change that reuses the stored dataset.
Change: added one Block of self-attention among the 64 candidate queries after the cross-attention (`model.cand_self_attn`, default True; no wind bias). Inputs unchanged (no leakage). Stages: train diagnose only.
Expected effect: ap_all 0.146 -> 0.16+, ap_obs 0.177 -> 0.2. If no gain, revert and try reading tokens (H3a) or n_train_scen 1000.
PAPER IMPACT: Algorithm 1 decoder should add a self-attention layer over candidate queries after the cross-attention.
Result: ap_all 0.150, ap_prior_all 0.097, ratio_vs_prior 1.552, ap_obs 0.184, ap_prior_obs 0.128, frac_observable 0.586, f1_all 0.224, gate_passed False


## Iteration 7: more training scenarios, 1000 (H4)
Hypothesis: doubling scenarios 400 -> 800 gave +0.011 AP (iter 5) and the model still overfits the static labels; 1000 distinct scenarios is the cap allowed at dev scale.
Change: dev preset n_train_scen 800 -> 1000 (config.py). Physics, features and model unchanged; iter 6 self-attention kept (+0.004). Needs bank/dataset regeneration.
Expected effect: ap_all 0.150 -> 0.157+, smaller train/val gap. If small, next is reading tokens (H3a) or a recurrent belief (H2).
PAPER IMPACT: none (full preset already uses 2000 scenarios).
Result: ap_all 0.154, ap_prior_all 0.097, ratio_vs_prior 1.597, ap_obs 0.187, ap_prior_obs 0.128, frac_observable 0.586, f1_all 0.226, gate_passed False


## Iteration 8: stronger dropout (H4 regularization)
Hypothesis: the net still overfits (train loss 0.130 -> 0.063 while val AP peaks at epoch 7 and then falls; val focal rises). More dropout (also in attention and the MC-dropout ensemble) should delay memorisation of the 1000 training scenarios. Symmetry augmentation was rejected: stack heights and the building map are tied to fixed sites, so flips/rotations are not physically valid.
Change: model.dropout 0.1 -> 0.2 (config.py). Data, features and physics unchanged. Stages: train diagnose only.
Expected effect: ap_all 0.154 -> 0.16+, later and higher AP peak. If no gain, revert to 0.1 and try reading tokens (H3a) or a recurrent belief (H2).
PAPER IMPACT: none (hyper-parameter only).
Result: ap_all 0.159, ap_prior_all 0.097, ratio_vs_prior 1.642, ap_obs 0.196, ap_prior_obs 0.128, frac_observable 0.586, f1_all 0.227, gate_passed False


## Iteration 9: lattice-token dropout (H4 regularization)
Hypothesis: the net still memorises the 1000 training scenarios (val AP peaks near epoch 9, then falls). Dropping whole Kriging-lattice tokens forces the decoder to rely on redundant evidence and on the physics prior/adjoint features instead of memorising patches.
Change: model.token_drop = 0.2 (new, config.py). In AttributionNet.tokens, during training (and MC-dropout passes) each (frame, patch) token is zeroed with prob 0.2 and the rest rescaled. Data, features and physics unchanged. Stages: train diagnose only.
Expected effect: ap_all 0.159 -> 0.17, later AP peak. If no gain, set token_drop 0 and try a recurrent belief (H2) or reading tokens (H3a).
PAPER IMPACT: none (regularization detail).
Result: ap_all 0.140, ap_prior_all 0.097, ratio_vs_prior 1.451, ap_obs 0.172, ap_prior_obs 0.128, frac_observable 0.586, f1_all 0.215, gate_passed False


## Iteration 10: revert lattice-token dropout
Hypothesis: iteration 9 token dropout hurt (ap_all 0.159 -> 0.140, ap_obs 0.196 -> 0.172), so the lattice evidence is not redundant enough to survive random token removal.
Change: model.token_drop 0.2 -> 0.0 (config.py), restoring the iteration 8 configuration (dropout 0.2). Stages: train diagnose only.
Expected effect: ap_all returns to ~0.159 (iteration 8 level; small noise possible).
PAPER IMPACT: none.
Result: ap_all 0.140, ap_prior_all 0.097, ratio_vs_prior 1.451, ap_obs 0.172, ap_prior_obs 0.128, frac_observable 0.586, f1_all 0.215, gate_passed False


## Iteration 11: fix train-stage config refresh (token_drop revert never applied)
Hypothesis: iteration 10 matched iteration 9 exactly because the train stage refreshes only a whitelist of ModelCfg fields from the preset and `token_drop` was not in it; results/dev/config.json kept token_drop = 0.2, so the "revert" retrained with token dropout still on.
Change: added "token_drop" to the refreshed fields in pipeline.py (train stage). config.py has token_drop = 0.0, so this run is the true iteration 8 configuration (dropout 0.2, no token dropout). Stages: train diagnose only.
Expected effect: ap_all returns to ~0.159, ap_obs ~0.196.
PAPER IMPACT: none.
Result: ap_all 0.159, ap_prior_all 0.097, ratio_vs_prior 1.642, ap_obs 0.196, ap_prior_obs 0.128, frac_observable 0.586, f1_all 0.227, gate_passed False



## Iteration 12: dropout 0.3 (H4 regularization)
Hypothesis: dropout 0.1 -> 0.2 gave +0.005 AP (iter 8); the net still overfits after ~epoch 9, so one more step may help. Last iteration: low-risk continuation of the only trend that helped.
Change: model.dropout 0.2 -> 0.3 (config.py; in the train-stage refresh whitelist). Data, features, physics unchanged. Stages: train diagnose. If worse, the 0.2 config (iter 8/11) is the best known.
Expected effect: ap_all 0.159 -> ~0.163.
PAPER IMPACT: none (hyper-parameter only).
Result: ap_all 0.163, ap_prior_all 0.097, ratio_vs_prior 1.687, ap_obs 0.203, ap_prior_obs 0.128, frac_observable 0.586, f1_all 0.235, gate_passed False



## Iteration 13: calibrated puff operator (H7a)
Hypothesis: the FV-vs-puff operator mismatch limits the physics prior and every feature built on it (prior AP 0.097 vs 0.28 under the inverse crime). The puff operator's free parameters can be calibrated by least squares against FV fields of TRAINING scenarios (tracer-style calibration; truth stays FV, inversion stays puff, so no inverse crime).
Change: new `ModelCfg.puff_stability/puff_sigma_scale/puff_sigma0` passed to both PuffOperators in env.py (PuffOperator got `sigma_scale`). Scan on 12 training scenarios x 3 steps x 40 random receptors at flight levels (FV excess over bg vs puff A r, single fitted gain): correlation D/scale 1/sigma0 5 (old) 0.79 -> E/scale 1.3/sigma0 30 0.87 (D best 0.82; optimum flat for sigma0 30-45). Best gain ~0.65, i.e. the puff over-predicts ~1.5x, absorbed by the strength scale. Scan script in this session was /tmp/calib.py (not kept). Stages: dataset train diagnose (bank unchanged; prior/adjoint features are stored in the dataset). Note: smoke.sh could not run in this session (cvxpy not importable under python3); only py_compile and a direct PuffOperator call were checked.
Expected effect: ap_prior_all 0.097 -> 0.12+, ap_all 0.163 -> 0.18+. If the gain is small, next is (c) lookback emission columns (env.window_system), then H1/H2.
PAPER IMPACT: the inversion operator should be described as a Gaussian puff with Pasquill class E urban sigmas scaled by 1.3 and initial size 30 m, calibrated against reference-solver fields on training scenarios.
Result: SMOKE TEST FAILED (stages not run)
```

==================================== ERRORS ====================================
_____________________ ERROR collecting tests/test_core.py ______________________
ImportError while importing test module '/data/home/ad/21503254/air-quality-monitoring/code/tests/test_core.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
/home/ad/21503254/anaconda3/lib/python3.12/importlib/__init__.py:90: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
tests/test_core.py:13: in <module>
    from aqm.inversion import polynomial_background_basis, solve_window
aqm/inversion.py:17: in <module>
    import cvxpy as cp
E   ModuleNotFoundError: No module named 'cvxpy'
=========================== short test summary info ============================
ERROR tests/test_core.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 error in 0.50s
```



## Iteration 14: re-queue calibrated puff operator (H7a), unchanged
Hypothesis: iteration 13's smoke test failed only because `python3` in the session resolved to the conda interpreter without cvxpy (ModuleNotFoundError in aqm/inversion.py), not because of a code defect; the stages were never run, so H7a is still untested.
Change: none (code identical to iteration 13; py_compile OK). smoke.sh again could not run in this session (same cvxpy ImportError; I could not switch interpreter). Stages: dataset train diagnose. The loop's environment should be checked: smoke passed through iteration 12 with a Python that had cvxpy.
Expected effect: ap_prior_all 0.097 -> 0.12+, ap_all 0.163 -> 0.18+.
PAPER IMPACT: same as iteration 13 (puff operator: Pasquill class E urban sigmas x1.3, initial size 30 m, calibrated on training-scenario FV fields).
Result: SMOKE TEST FAILED (stages not run)
```

==================================== ERRORS ====================================
_____________________ ERROR collecting tests/test_core.py ______________________
ImportError while importing test module '/data/home/ad/21503254/air-quality-monitoring/code/tests/test_core.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
/home/ad/21503254/anaconda3/lib/python3.12/importlib/__init__.py:90: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
tests/test_core.py:13: in <module>
    from aqm.inversion import polynomial_background_basis, solve_window
aqm/inversion.py:17: in <module>
    import cvxpy as cp
E   ModuleNotFoundError: No module named 'cvxpy'
=========================== short test summary info ============================
ERROR tests/test_core.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 error in 0.46s
```



## Iteration 15: re-queue calibrated puff operator (H7a), unchanged (third attempt)
Hypothesis: iterations 13 and 14 both failed the smoke test with `ModuleNotFoundError: No module named 'cvxpy'` (session `python3` = /home/ad/21503254/anaconda3/bin/python3, which lacks cvxpy); no stage has ever run with the H7a code, so it is still untested.
Change: none (code identical to iteration 13). smoke.sh was re-run this session and failed identically at test collection (environment, not code). I did not pip-install into the shared environment or switch interpreters (not permitted in this session). ACTION NEEDED from the operator: make the interpreter used by the agent session (PATH `python3`) the one with cvxpy/torch (e.g. activate the project env before `agent/loop.sh`), otherwise every remaining iteration will be wasted. Stages: dataset train diagnose.
Expected effect: ap_prior_all 0.097 -> 0.12+, ap_all 0.163 -> 0.18+.
PAPER IMPACT: same as iteration 13 (puff operator: Pasquill class E urban sigmas x1.3, initial size 30 m, calibrated on training-scenario FV fields).
Result: SMOKE TEST FAILED (stages not run)
```

==================================== ERRORS ====================================
_____________________ ERROR collecting tests/test_core.py ______________________
ImportError while importing test module '/data/home/ad/21503254/air-quality-monitoring/code/tests/test_core.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
/home/ad/21503254/anaconda3/lib/python3.12/importlib/__init__.py:90: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
tests/test_core.py:13: in <module>
    from aqm.inversion import polynomial_background_basis, solve_window
aqm/inversion.py:17: in <module>
    import cvxpy as cp
E   ModuleNotFoundError: No module named 'cvxpy'
=========================== short test summary info ============================
ERROR tests/test_core.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 error in 0.46s
```


## Iteration 16: re-queue calibrated puff operator (H7a), unchanged (fourth attempt)
Hypothesis: iterations 13-15 failed only because session python3 lacks cvxpy; H7a is still untested.
Change: none (code identical to iteration 13). Re-checked: import cvxpy fails again; no other interpreter is reachable from this session. ACTION NEEDED from the operator: run agent/loop.sh with the project env activated (cvxpy/torch). Stages: dataset train diagnose.
Expected effect: ap_prior_all 0.097 -> 0.12+, ap_all 0.163 -> 0.18+.
PAPER IMPACT: same as iteration 13 (puff operator: class E urban sigmas x1.3, initial size 30 m, calibrated on training-scenario FV fields).
Result: SMOKE TEST FAILED (stages not run)
```

==================================== ERRORS ====================================
_____________________ ERROR collecting tests/test_core.py ______________________
ImportError while importing test module '/data/home/ad/21503254/air-quality-monitoring/code/tests/test_core.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
/home/ad/21503254/anaconda3/lib/python3.12/importlib/__init__.py:90: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
tests/test_core.py:13: in <module>
    from aqm.inversion import polynomial_background_basis, solve_window
aqm/inversion.py:17: in <module>
    import cvxpy as cp
E   ModuleNotFoundError: No module named 'cvxpy'
=========================== short test summary info ============================
ERROR tests/test_core.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 error in 0.46s
```


## Iteration 18: run calibrated puff operator (H7a), unchanged (fifth attempt)
Hypothesis: iterations 13-16 failed only on the interpreter (no cvxpy); H7a is still untested. This session's python3 is the `aqm` conda env (cvxpy+torch present) and smoke.sh passes (10 tests + tiny e2e).
Change: none (code identical to iteration 13). Stages: dataset train diagnose.
Expected effect: ap_prior_all 0.097 -> 0.12+, ap_all 0.163 -> 0.18+.
PAPER IMPACT: same as iteration 13 (puff operator: class E urban sigmas x1.3, initial size 30 m, calibrated on training-scenario FV fields).
Result: ap_all 0.190, ap_prior_all 0.113, ratio_vs_prior 1.676, ap_obs 0.233, ap_prior_obs 0.145, frac_observable 0.638, f1_all 0.239, gate_passed False



## Iteration 19: emission lookback columns in the physics prior (H7c)
Hypothesis: plumes observed in the window were emitted before it; with emission columns only inside the window the FISTA prior (and the adjoint feature) cannot explain them. Reviewer check: lookback gave +0.06 AP under the inverse crime.
Change: `ModelCfg.prior_lookback = 8`: `env.window_system(lookback=8)` adds 8 emission frames before the first observation frame (columns only; readings, background and offset design unchanged); `fista_prior(We=...)` fits emission frames H+8 and the last W columns are passed on as before (prior and adjoint feature keep shape). Truth stays FV, inversion stays puff; no ground truth used. Stages: bank dataset train diagnose is not needed for bank; dataset train diagnose.
Expected effect: ap_prior_all 0.113 -> 0.13+, ap_all 0.190 -> 0.21+.
PAPER IMPACT: the inversion's emission-rate unknowns span the window plus 8 earlier frames (transport delay); update the system model/Algorithm 1 accordingly.
Result: ap_all 0.189, ap_prior_all 0.114, ratio_vs_prior 1.656, ap_obs 0.231, ap_prior_obs 0.147, frac_observable 0.638, f1_all 0.239, gate_passed False



## Iteration 20: tune FISTA group-lasso weight mu_prior (H5)
Hypothesis: the prior's mu = 0.3 was never tuned; with mu too small the group lasso lets noise/background leakage produce spurious candidates, so ranking by prior strength is poor (ap_prior_all 0.114), and the network's prior and adjoint-fed inputs inherit that.
Change: `ModelCfg.mu_prior` 0.3 -> 8.0. Offline scan (16 validation scenarios, sticky trajectories, steps 12/20/30, current code, prior AP): mu 0.03: 0.097, 0.1: 0.109, 0.3: 0.130, 1: 0.167, 2: 0.181, 4: 0.187, 8: 0.195, 16: 0.192. No ground truth enters the prior (labels only score the scan; a single scalar hyperparameter chosen on validation scenarios). Stages: dataset train diagnose (prior is stored in the dataset).
Expected effect: ap_prior_all 0.114 -> 0.18+, ap_all 0.189 -> 0.21+.
PAPER IMPACT: group-sparsity weight mu of Eq. (19) set to 8 (whitened residual units, s_scale 5e5) instead of 0.3.
Result: ap_all 0.189, ap_prior_all 0.114, ratio_vs_prior 1.656, ap_obs 0.231, ap_prior_obs 0.147, frac_observable 0.638, f1_all 0.239, gate_passed False


## Reviewer note (2027-01-01)
Iteration 20 was NOT a test of mu_prior = 8: the dataset stage loaded results/dev/config.json, which still had
mu_prior = 0.3, so the prior was regenerated with 0.3 (same class of bug as token_drop in iteration 11). Its
score (0.189/0.114) is therefore iteration 19 retrained. Fixed in pipeline.py: prior/operator fields
(mu_prior, prior_lookback, prior_span, adjoint, puff_*) are now always taken from the current preset and the dataset
stage rewrites config.json. Iteration 19 (lookback 8) gave no gain (0.189 vs 0.190): drop it unless combined with mu.
Rerun `dataset train diagnose` with mu_prior = 8 to test the real effect.
