"""P2 sanity experiment: does the 3D operator (with altitude) matter, and do the
offset/background nuisance terms matter, under a mismatched generator?

Ground truth : aqm.fv3d (3D finite volume, sheared wind, K_z(z), deposition, inflow).
Inversion    : aqm.dispersion.PuffOperator (Gaussian puff) + aqm.inversion.solve_window.
Configs      :
  3d          receptors at the true flight altitude, offsets + smooth background estimated
  2d_plane    same, but receptors placed at source height (the old horizontal-plane model)
  3d_no_bias  3D operator, offsets ignored (old P1 without b_t)
  crime       3D operator on readings synthesised BY THE SAME operator (true wind,
              same sampling geometry, sensor noise only): the inverse-crime
              upper bound, to show how much of the error is model mismatch
Swept        : flight altitude h.

Usage
-----
  python experiments/p2_altitude_mismatch.py --episodes 5 --altitudes 30 60 100 --out results/p2_alt
Outputs a CSV with one row per (episode, altitude, config) and a summary figure.
Runtime with defaults: a few minutes on a laptop.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from aqm.dispersion import PuffOperator                      # noqa: E402
from aqm.fv3d import FV3DSolver, Grid3D, Meteo, Source       # noqa: E402
from aqm.inversion import polynomial_background_basis, solve_window  # noqa: E402
from aqm.metrics import ospa, precision_recall, relative_strength_error  # noqa: E402
from aqm.sensing import LowCostSensor, SensorParams, noise_variance, path_points  # noqa: E402


def make_episode(rng, grid: Grid3D, n_cand_side=8, K=3):
    xs = np.linspace(250, grid.Lx - 250, n_cand_side)
    cand = np.array([(x, y, 3.0) for x in xs for y in xs])
    true_idx = np.sort(rng.choice(len(cand), K, replace=False))
    base = rng.uniform(2e5, 1e6, K)              # ug/s
    phase = rng.uniform(0, 2 * np.pi, K)
    period = rng.uniform(1800, 3600, K)

    def rate_fn(k):
        return lambda t: base[k] * (1 + 0.3 * np.sin(2 * np.pi * t / period[k] + phase[k]))
    sources = [Source(*cand[i], rate=rate_fn(k)) for k, i in enumerate(true_idx)]
    return cand, true_idx, sources, base


def uav_tracks(rng, grid, N, spacing=250.0):
    """Non-adaptive baseline sampling: each UAV flies a boustrophedon (lawnmower)
    sweep of its own quadrant and returns along the same path.  Returns a list of
    (pos(s), s0) where pos maps arc length s (m) to a horizontal position."""
    quads = [(0, 0), (1, 0), (0, 1), (1, 1)]
    tracks = []
    for i in range(N):
        qx, qy = quads[i % 4]
        x0, x1 = 100 + qx * grid.Lx / 2, (qx + 1) * grid.Lx / 2 - 100
        y0, y1 = 100 + qy * grid.Ly / 2, (qy + 1) * grid.Ly / 2 - 100
        ys = np.arange(y0, y1 + 1e-6, spacing)
        pts = []
        for j, yy in enumerate(ys):
            pts += [[x0, yy], [x1, yy]] if j % 2 == 0 else [[x1, yy], [x0, yy]]
        pts = np.array(pts)
        corners = np.vstack([pts, pts[::-1][1:]])          # out and back: closed loop
        seg = np.linalg.norm(np.diff(corners, axis=0), axis=1)
        keep = seg > 0
        corners = np.vstack([corners[:1], corners[1:][keep]])
        seg = seg[keep]
        perim = seg.sum()
        start = rng.uniform(0, perim)

        def pos(s, corners=corners, seg=seg, perim=perim):
            s = s % perim
            cum = np.concatenate([[0], np.cumsum(seg)])
            j = min(np.searchsorted(cum, s, side="right") - 1, len(seg) - 1)
            f = (s - cum[j]) / seg[j]
            return corners[j] + f * (corners[j + 1] - corners[j])
        tracks.append((pos, start))
    return tracks


def run_episode(seed, h, args):
    rng = np.random.default_rng(seed)
    grid = Grid3D(nx=args.nx, ny=args.nx, nz=args.nz, H=args.zmix)
    cand, true_idx, sources, base = make_episode(rng, grid, K=args.K)
    dt, T, spin = args.dt, args.steps, args.spinup
    W = args.window
    # --- meteorology per step (truth) ---
    n_tot = spin + T
    speed = np.clip(4.0 + rng.normal(0, 0.3, n_tot).cumsum() * 0.2, 2.5, 7.0)
    direc = np.deg2rad(20.0) + np.cumsum(rng.normal(0, np.deg2rad(3.0), n_tot))
    bg_level = rng.uniform(5, 12)

    def c_in(x, y, z):
        return bg_level + 2.0 * (np.asarray(y) / grid.Ly - 0.5)
    solver = FV3DSolver(grid=grid, v_d=0.002)
    solver.set_initial(bg_level)
    # --- sensors / platforms ---
    sp = SensorParams()
    sensors = [LowCostSensor(sp, rng) for _ in range(args.N)]
    tracks = uav_tracks(rng, grid, args.N)
    stations = np.array([[400, 400, 3.0], [1600, 1000, 3.0], [900, 1650, 3.0]])
    rh = 60.0
    readings = []   # (step, kind, uav, pts(P,3), y, sigma)
    for n in range(n_tot):
        met = Meteo(speed_ref=speed[n], dir_ref=direc[n])
        solver.step(dt, met, sources, c_in)
        if n < spin:
            continue
        step = n - spin
        t_end = (n + 1) * dt
        for i, (pos, s0) in enumerate(tracks):
            sensors[i].step_drift()
            for r in range(args.reads):
                s_mid = s0 + 5.0 * (step * dt + (r + 1) * dt / args.reads)
                p1 = np.r_[pos(s_mid), h]
                p0 = np.r_[pos(s_mid - 5.0 * args.Ta), h]
                pts = path_points(p0, p1, 5)
                cbar = solver.sample(pts).mean()
                _, ycal = sensors[i].read(cbar, rh)
                readings.append((step, "uav", i, pts, ycal, None))
        for m, st in enumerate(stations):
            val = solver.sample(st[None, :])[0] + rng.normal(0, args.sigma_st)
            readings.append((step, "st", -1, st[None, :], val, args.sigma_st))
    # --- true emission profile over the evaluation window (last W steps) ---
    taus = list(range(T - W, T))
    theta_true = np.zeros((len(cand), W))
    for k, i in enumerate(true_idx):
        for w, tau in enumerate(taus):
            tmid = (spin + tau + 0.5) * dt
            theta_true[i, w] = sources[k].rate(tmid)
    # --- inversion-side wind: domain-mean at 10 m with measurement error ---
    ws_meas = np.clip(speed + rng.normal(0, 0.3, n_tot), 0.5, None)
    wd_meas = direc + rng.normal(0, np.deg2rad(5.0), n_tot)
    rows = []
    for cfg in args.configs:
        z_override = 3.0 if cfg == "2d_plane" else None
        op = PuffOperator(cand, dt, ws_meas[spin:], wd_meas[spin:], stability="D",
                          zmix=args.zmix, n_sub=4)
        A, y, sig, otau, ouav, Phi = [], [], [], [], [], []
        for (step, kind, i, pts, val, s) in readings:
            if step < T - W:
                continue
            P = pts.copy()
            if z_override is not None and kind == "uav":
                P[:, 2] = z_override
            t_obs = (step + 1) * dt
            blocks = np.hstack([op.block(P, t_obs, tau) for tau in taus]).mean(axis=0)
            A.append(blocks)
            y.append(val)
            otau.append(step - (T - W))
            ouav.append(i)
            Phi.append(polynomial_background_basis(pts, grid.Lx, grid.Ly).mean(axis=0))
            if kind == "uav":
                sig.append(np.sqrt(noise_variance(max(val, 0.0), sp)))
            else:
                sig.append(s)
        A, y, sig, Phi = map(np.asarray, (A, y, sig, Phi))
        if cfg == "crime":
            op_true = PuffOperator(cand, dt, speed[spin:], direc[spin:], stability="D", zmix=args.zmix, n_sub=4)
            A_true = []
            for (step, kind, i, pts, val, s) in readings:
                if step < T - W:
                    continue
                A_true.append(np.hstack([op_true.block(pts, (step + 1) * dt, tau) for tau in taus]).mean(axis=0))
            y = np.asarray(A_true) @ theta_true.flatten(order="F") + bg_level + rng.normal(0, sig)
        t0 = time.time()
        if args.debug:
            sig_part = A @ theta_true.flatten(order="F")
            print(f"[{cfg}] model-predicted plume signal at obs: max={sig_part.max():.2f} p90={np.quantile(sig_part,0.9):.2f}; y range {y.min():.1f}..{y.max():.1f}")
        sol = solve_window(A, y, sig, otau, ouav, Phi, len(cand), W, args.N,
                           mu=args.mu, nu=args.nu, sigma_b=sp.sigma_b, s_scale=args.s_scale,
                           use_bias=(cfg != "3d_no_bias"), use_background=True,
                           refit_frac=(args.refit_frac if args.refit_frac >= 0 else None))
        s_th = args.sth_frac * base.min()
        est = sol.active(s_th)
        prec, rec = precision_recall(est, true_idx)
        if args.debug:
            top = np.argsort(-sol.theta.mean(1))[:6]
            print(f"[{cfg}] true {list(true_idx)} base {np.round(base/1e3)} | top {list(top)} {np.round(sol.theta.mean(1)[top]/1e3)} | s_th {s_th/1e3:.0f}k")
        rows.append(dict(seed=seed, altitude=h, config=cfg, status=sol.status,
                         ospa=ospa(cand[est, :2], cand[true_idx, :2], c=500.0),
                         K_true=len(true_idx), K_hat=len(est), precision=prec, recall=rec,
                         strength_rel_err=relative_strength_error(sol.theta, theta_true, true_idx),
                         n_obs=len(y), solve_s=time.time() - t0))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--altitudes", type=float, nargs="+", default=[30, 60, 100])
    ap.add_argument("--configs", nargs="+", default=["3d", "2d_plane", "3d_no_bias", "crime"])
    ap.add_argument("--N", type=int, default=4)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--dt", type=float, default=60.0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--spinup", type=int, default=10)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--reads", type=int, default=6, help="readings per UAV per step")
    ap.add_argument("--Ta", type=float, default=10.0)
    ap.add_argument("--sigma_st", type=float, default=1.0)
    ap.add_argument("--nx", type=int, default=40)
    ap.add_argument("--nz", type=int, default=20)
    ap.add_argument("--zmix", type=float, default=300.0)
    ap.add_argument("--mu", type=float, default=0.3)
    ap.add_argument("--nu", type=float, default=0.2)
    ap.add_argument("--sth_frac", type=float, default=0.25)
    ap.add_argument("--s_scale", type=float, default=1e5, help="emission scale (ug/s) for conditioning; mu/nu act on rates in these units")
    ap.add_argument("--out", default="results/p2_alt")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--refit_frac", type=float, default=0.2,
                    help="support = rows with mean >= frac*max, re-estimated without the group penalty; <0 disables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for e in range(args.episodes):
        for h in args.altitudes:
            t0 = time.time()
            rows += run_episode(1000 + e, h, args)
            print(f"episode {e} h={h:.0f} m done in {time.time() - t0:.1f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "results.csv"), index=False)
    summ = df.groupby(["config", "altitude"])[["ospa", "precision", "recall", "strength_rel_err"]].agg(["mean", "std"])
    print(summ.round(3).to_string())
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
        for cfg, g in df.groupby("config"):
            m = g.groupby("altitude").mean(numeric_only=True)
            ax[0].plot(m.index, m["ospa"], marker="o", label=cfg)
            ax[1].plot(m.index, m["strength_rel_err"], marker="o", label=cfg)
        ax[0].set_xlabel("Flight altitude (m)"); ax[0].set_ylabel("OSPA (m)")
        ax[1].set_xlabel("Flight altitude (m)"); ax[1].set_ylabel("Relative strength error")
        ax[0].legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "summary.png"), dpi=200)
    except Exception as exc:  # plotting is optional
        print("plot skipped:", exc)


if __name__ == "__main__":
    main()
