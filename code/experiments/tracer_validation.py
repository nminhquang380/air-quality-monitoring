"""Validate the inversion operator on tracer field data with a known release.

The physics-prior inversion (Eq. (19), static sensors, no offsets) is run with a
steady Gaussian plume per averaging period on a candidate grid, and the estimated
location and release rate are compared with the known source.  This is the
"real-data anchoring" of the inversion operator; it does not involve UAVs.

Input format (two CSV files)
----------------------------
receptors.csv : period, x, y, z, conc        (x, y, z in m; conc in mass/m^3 units
                                               consistent with the rate units below)
met.csv       : period, wind_speed, wind_dir_from_deg, stability   (Pasquill A-F)

Candidate datasets: Kincaid (tall-stack SF6 release, hourly arcs 0.5-50 km, used for
mobile STE by Park & Oh, Inf. Fusion 2020; distributed with the "Model Validation Kit"
of the HARMO initiative), Prairie Grass, FFT-07 and Joint Urban 2003 (on request).
Convert the dataset to the two CSV files above (a converter per dataset is a TODO).

Example
-------
  python experiments/tracer_validation.py --receptors rec.csv --met met.csv \
      --src 0 0 187 --rate 12.1e6 --extent -3000 3000 -3000 3000 --spacing 250 --zsrc 187

Self-test (synthetic tracer data from the FV generator):
  python experiments/tracer_validation.py --demo
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aqm.dispersion import met_to_math_dir, steady_plume          # noqa: E402
from aqm.inversion import solve_window                            # noqa: E402


def demo_data(seed=0):
    from aqm.fv3d import FV3DSolver, Grid3D, Meteo, Source
    rng = np.random.default_rng(seed)
    g = Grid3D(Lx=3000, Ly=3000, H=400, nx=60, ny=60, nz=20)
    src = (850.0, 1550.0, 10.0)        # on the 100 m candidate lattice of the demo
    Q = 2e6
    rows, mets = [], []
    solver = FV3DSolver(grid=g)
    for p in range(4):
        wd_from = 270 + rng.normal(0, 8)           # westerly
        ws = 4 + rng.normal(0, 0.5)
        met = Meteo(speed_ref=ws, dir_ref=float(met_to_math_dir(wd_from)))
        solver.set_initial(0.0)
        solver.step(1200, met, [Source(*src, rate=lambda t: Q)], 0.0)   # 20-min spin-up per period
        for r in [500, 1000, 1500]:                                       # arcs downwind
            for a in np.linspace(-25, 25, 11):
                th = np.deg2rad(a) + float(met_to_math_dir(wd_from))
                x, y = src[0] + r * np.cos(th), src[1] + r * np.sin(th)
                if 0 < x < g.Lx and 0 < y < g.Ly:
                    c = solver.sample(np.array([[x, y, 1.5]]))[0] * (1 + rng.normal(0, 0.1))
                    rows.append((p, x, y, 1.5, c))
        mets.append((p, ws, wd_from, "D"))
    rec = pd.DataFrame(rows, columns=["period", "x", "y", "z", "conc"])
    met = pd.DataFrame(mets, columns=["period", "wind_speed", "wind_dir_from_deg", "stability"])
    return rec, met, np.array(src), Q, (0, g.Lx, 0, g.Ly)


def run(rec, met, src_true, Q_true, extent, spacing, zsrc, mu, sigma_rel, sigma_abs,
        stability="met", rate_scale=1e6):
    """stability: 'met' uses the class in met.csv; 'auto' selects the Pasquill class
    with the smallest penalized misfit (multiple-model selection)."""
    if stability == "auto":
        best = None
        for cls in "ABCDEF":
            m2 = met.copy()
            m2["stability"] = cls
            r = run(rec, m2, src_true, Q_true, extent, spacing, zsrc, mu, sigma_rel, sigma_abs,
                    "met", rate_scale)
            if best is None or r["objective"] < best["objective"]:
                best = dict(r, stability=cls)
        return best
    x0, x1, y0, y1 = extent
    xs = np.arange(x0 + spacing / 2, x1, spacing)
    ys = np.arange(y0 + spacing / 2, y1, spacing)
    cand = np.array([(x, y, zsrc) for x in xs for y in ys])
    periods = sorted(rec["period"].unique())
    W, Nc = len(periods), len(cand)
    A_rows, y, sig, otau = [], [], [], []
    for w, p in enumerate(periods):
        r = rec[rec["period"] == p]
        m = met[met["period"] == p].iloc[0]
        pts = r[["x", "y", "z"]].to_numpy(float)
        G = np.column_stack([steady_plume(pts, c, m["wind_speed"], float(met_to_math_dir(m["wind_dir_from_deg"])),
                                          str(m["stability"])) for c in cand])
        block = np.zeros((len(r), Nc * W))
        block[:, w * Nc:(w + 1) * Nc] = G
        A_rows.append(block)
        conc = r["conc"].to_numpy(float)
        y.append(conc)
        sig.append(np.sqrt((sigma_abs if sigma_abs and sigma_abs > 0 else 0.0) ** 2 + (sigma_rel * conc) ** 2))
        otau += [w] * len(r)
    A, y, sig = np.vstack(A_rows), np.concatenate(y), np.concatenate(sig)
    if sigma_abs is None or sigma_abs <= 0:
        # detection-limit-like floor; a tiny floor makes null readings dominate the misfit
        sig = np.sqrt(sig ** 2 + (0.02 * y.max()) ** 2)
    Phi = np.ones((len(y), 1))
    sol = solve_window(A, y, sig, otau, -np.ones(len(y), int), Phi, Nc, W, 1, mu=mu, nu=0.0,
                       s_scale=rate_scale, use_bias=False, use_background=True, refit_frac=0.5)
    rm = sol.theta.mean(axis=1)
    k = int(np.argmax(rm))
    out = dict(status=sol.status, objective=sol.objective, est_x=cand[k, 0], est_y=cand[k, 1], est_rate=rm[k])
    if src_true is not None:
        out["loc_err_m"] = float(np.linalg.norm(cand[k, :2] - np.asarray(src_true[:2])))
        out["rate_ratio"] = float(rm[k] / Q_true) if Q_true else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--receptors")
    ap.add_argument("--met")
    ap.add_argument("--src", type=float, nargs=3, default=None)
    ap.add_argument("--rate", type=float, default=None)
    ap.add_argument("--extent", type=float, nargs=4, default=None)
    ap.add_argument("--spacing", type=float, default=250.0)
    ap.add_argument("--zsrc", type=float, default=10.0)
    ap.add_argument("--mu", type=float, default=0.5)
    ap.add_argument("--sigma_rel", type=float, default=0.2)
    ap.add_argument("--sigma_abs", type=float, default=-1.0, help="noise floor; <=0 uses 2%% of the max reading")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--stability", default="auto", help="'auto' (select A-F by misfit) or 'met' (use met.csv)")
    ap.add_argument("--rate_scale", type=float, default=1e6, help="typical release rate, for conditioning only")
    args = ap.parse_args()
    if args.demo:
        rec, met, src, Q, extent = demo_data()
        res = run(rec, met, src, Q, extent, 100.0, src[2], args.mu, args.sigma_rel, None,
                  args.stability, args.rate_scale)
    else:
        rec, met = pd.read_csv(args.receptors), pd.read_csv(args.met)
        extent = args.extent or (rec.x.min(), rec.x.max(), rec.y.min(), rec.y.max())
        res = run(rec, met, args.src, args.rate, extent, args.spacing, args.zsrc, args.mu,
                  args.sigma_rel, args.sigma_abs, args.stability, args.rate_scale)
    for k, v in res.items():
        print(f"{k:>10}: {v}")


if __name__ == "__main__":
    main()
