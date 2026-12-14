"""P4 groundwork: how flight altitude, sensor noise and model error bound attribution.

Panel (a) CRB on the position of a single ground-level source from a crosswind
          transect of N_s readings at downwind distance d, versus flight altitude h,
          under the heteroscedastic noise of Eq. (6).
Panel (b) Misspecified CRB on the strengths of three sources with known locations
          when the inversion operator (stability D, measured wind direction) differs
          from the truth (stability C, wind direction off by `--dir_err` deg):
          variance part vs squared-bias part, versus flight altitude.

  python experiments/crb_demo.py --out results/crb
All quantities come from the analytical Gaussian plume; no ground truth simulation.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aqm.crb import crb, fim_gaussian, mcrb_linear          # noqa: E402
from aqm.dispersion import steady_plume                     # noqa: E402


def transect(d, h, n=21, half_width=300.0):
    ys = np.linspace(-half_width, half_width, n)
    return np.column_stack([np.full(n, d), ys, np.full(n, h)])


def position_crb(d, h, Q, sigma0, kappa, speed=4.0):
    rec = transect(d, h)

    def mean(th):
        return th[2] * steady_plume(rec, np.array([th[0], th[1], 3.0]), speed, 0.0, "D")

    def var(th):
        return sigma0 ** 2 + (kappa * mean(th)) ** 2
    th = np.array([0.0, 0.0, Q])
    J = fim_gaussian(mean, var, th, h=np.array([1.0, 1.0, 1e-3 * Q]))
    C = crb(J)
    return np.sqrt(C[0, 0]), np.sqrt(C[1, 1]), np.sqrt(C[2, 2]) / Q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--Q", type=float, default=5e5)
    ap.add_argument("--sigma0", type=float, default=2.0)
    ap.add_argument("--kappa", type=float, default=0.1)
    ap.add_argument("--dir_err", type=float, default=5.0)
    ap.add_argument("--out", default="results/crb")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    hs = np.arange(5, 155, 5.0)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for d in (300, 600, 1200):
        sx = [position_crb(d, h, args.Q, args.sigma0, args.kappa)[0] for h in hs]
        ax[0].semilogy(hs, sx, label=f"d = {d} m")
    ax[0].set_xlabel("Flight altitude h (m)")
    ax[0].set_ylabel("sqrt CRB along-wind position (m)")
    ax[0].legend(frameon=False, fontsize=7)
    # (b) misspecified CRB for strengths
    srcs = np.array([[0, 0, 3.0], [400, 150, 3.0], [200, -250, 3.0]])
    s_true = np.array([5e5, 3e5, 4e5])
    var_part, bias_part = [], []
    for h in hs:
        rec = np.vstack([transect(d, h, n=15) for d in (700, 1000, 1300)])
        A_ass = np.column_stack([steady_plume(rec, s, 4.0, 0.0, "D") for s in srcs])
        A_tru = np.column_stack([steady_plume(rec, s, 4.0, np.deg2rad(args.dir_err), "C") for s in srcs])
        mu_true = A_tru @ s_true
        Sigma = np.diag(args.sigma0 ** 2 + (args.kappa * mu_true) ** 2)
        M, s0, Finv = mcrb_linear(A_ass, A_tru, s_true, Sigma)
        var_part.append(np.sqrt(np.trace(Finv)) / np.linalg.norm(s_true))
        bias_part.append(np.linalg.norm(s0 - s_true) / np.linalg.norm(s_true))
    ax[1].semilogy(hs, var_part, label="variance (CRB) part")
    ax[1].semilogy(hs, bias_part, label="model-mismatch bias part")
    ax[1].set_xlabel("Flight altitude h (m)")
    ax[1].set_ylabel("Relative strength RMSE bound")
    ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "crb_vs_altitude.png"), dpi=200)
    np.savetxt(os.path.join(args.out, "mcrb_vs_altitude.csv"),
               np.column_stack([hs, var_part, bias_part]), delimiter=",",
               header="altitude_m,rel_rmse_variance,rel_bias", comments="")
    print("saved", os.path.join(args.out, "crb_vs_altitude.png"))


if __name__ == "__main__":
    main()
