## Iteration 0: baseline at dev scale (code as of d36642f)
Result: ap_all 0.072, ap_prior_all 0.065, ratio_vs_prior 1.100, ap_obs 0.088, ap_prior_obs 0.083, frac_observable 0.297, f1_all 0.113, gate_passed False

## Iteration 1: elevated stacks (H1)
Hypothesis: with all sources at 3 m only ~30% of active sources are seen at SNR>=2 by UAVs flying at 30-110 m; real urban emitters include stacks (10-60 m), which put plume at flight level.
Change: `candidates()` now gives each candidate site a fixed height (seeded, scenario-independent): 50% ground (3 m), 50% stacks uniform 15-60 m (`domain.stack_frac/stack_h_min/stack_h_max`). Truth (FV solver) and the puff operator both take height from the candidate list (inventory-known site heights), so no leakage and no inverse crime. Needs bank/dataset regeneration.
Expected effect: higher frac_observable (0.30 -> 0.5+), so ap_obs and ap_all rise.
PAPER IMPACT: system model must state that candidate sites have known heights, a mix of ground (3 m) and stack (15-60 m) emitters, instead of all sources at 3 m.

Result: ap_all 0.085, ap_prior_all 0.072, ratio_vs_prior 1.181, ap_obs 0.101, ap_prior_obs 0.091, frac_observable 0.321, f1_all 0.142, gate_passed False

