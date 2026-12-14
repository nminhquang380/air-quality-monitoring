# `code/` — physics, sensing and inversion groundwork (P2)

First, self-contained layer of the project: everything the paper's Section III
needs **before** the learned attribution model and the MARL policy are written.
Nothing here is tuned; the defaults are placeholders meant to be run, inspected
and then replaced by fitted values.

```
aqm/
  dispersion.py   inversion operator: 3D Gaussian puff, ground + mixing-height reflection (Eq. (4), G_{t,tau})
  fv3d.py         ground-truth generator: 3D finite-volume ADE (sheared wind, K_z(z), deposition, inflow)
  sensing.py      measurement model of Eqs. (5)-(6): gain(RH), path averaging, offset drift, heteroscedastic noise
  calibration.py  fit of the measurement model to co-location data; rotor-wash averaging window
  inversion.py    convex physics prior, Eq. (19): group sparsity + TV + offsets + smooth background (cvxpy)
  metrics.py      OSPA, precision/recall, strength error
  crb.py          Fisher information / CRB with heteroscedastic noise; misspecified CRB (linear case)
experiments/
  p2_altitude_mismatch.py  FV truth -> UAV readings -> inversion: 3D vs 2D-plane operator, with/without offsets, inverse-crime bound
  fit_lowcost.py           fit (a0, a_rh, sigma0, kappa, sigma_b) to co-location CSV (e.g. EPA PurpleAir/FRM data)
  rotorwash_window.py      choose T_a from paired body/boom series (e.g. EPA rotor-wash data)
  tracer_validation.py     validate the inversion operator on tracer field data with a known release
  crb_demo.py              CRB vs flight altitude; variance vs model-mismatch bias (P4 groundwork)
tests/test_core.py         fast unit tests
```

## Setup

```bash
cd code
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
python -m pytest -q tests                              # ~2 s
```

## What to run first (and what to look at)

| Command | Runtime | Look at |
|---|---|---|
| `python experiments/fit_lowcost.py --synthetic` | seconds | fitted parameters vs `_truth` (self-test) |
| `python experiments/rotorwash_window.py --synthetic` | seconds | R² vs averaging window |
| `python experiments/tracer_validation.py --demo` | ~10 s | location error and rate ratio under FV-vs-Gaussian mismatch |
| `python experiments/crb_demo.py` | ~1 s | `results/crb/crb_vs_altitude.png` |
| `python experiments/p2_altitude_mismatch.py --episodes 5` | ~6 min | `results/p2_alt/results.csv`, `summary.png` |

`p2_altitude_mismatch.py --debug` prints, per configuration, the true sources and
the top-ranked candidates, which is the quickest way to see *why* an episode fails
(unobserved plume, mismatch, or shrinkage).

## Real data (replace the synthetic self-tests)

1. **Low-cost sensor model** — EPA data behind Barkjohn et al., AMT 14:4617 (2021),
   doi:10.23719/1522388. Export to CSV and run `fit_lowcost.py --csv ... --ref ... --raw ... --rh ... --sensor ... --time ...`.
   Put the fitted `sigma0`, `kappa`, `sigma_b_per_block` (rescaled to the decision
   interval) and the gain into `SensorParams`.
2. **Averaging interval / rotor wash** — EPA data of Aurell & Gullett, Drones 8:73 (2024),
   doi:10.23719/1530478 → `rotorwash_window.py --xlsx ... --body ... --boom ...`.
3. **Operator validation on tracer data** — Kincaid (Model Validation Kit, used for
   mobile STE by Park & Oh, Inf. Fusion 54, 2020), Prairie Grass, FFT-07 or Joint
   Urban 2003. Convert to the two-CSV format documented in `tracer_validation.py`.

## Known limitations (to fix before the full environment)

* `fv3d.py` uses a uniform vertical grid; near-ground concentrations (stations, breathing
  height) need a stretched grid or a surface-layer sub-grid model.
* The inversion builds G with Python loops over candidates; fine for ~10^2 candidates,
  vectorize before scaling up.
* Stations report every decision step here; hourly averaging (time-averaged rows) is
  supported by the formulation but not yet wired into the experiment.
* `PuffOperator` uses Briggs urban sigmas for a plume as a proxy for puff growth; it is
  the deliberately coarse inversion model, not a reference.
