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


## Reviewer note (outside the loop, 2026-12-17)
Inverse-crime check run by the reviewer; results and the new top hypothesis H7 (FV-vs-puff operator mismatch)
are in PROGRAM.md under "Reviewer check". Gate revised to ap_all 0.28 / ap_obs 0.35 / ratio 1.2.
Iteration 2's emission rates (1-5 g/s PM) are at the high end for urban point sources; keep them for now but
do not raise them further.

