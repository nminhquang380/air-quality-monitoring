"""Fit the measurement model (Eq. (6)) to co-location data of a low-cost PM2.5 sensor
and a reference monitor, and write the fitted parameters to JSON.

Real data
---------
Any CSV with a reference column, a raw low-cost column and relative humidity works.
Recommended public source: the EPA data set behind Barkjohn et al., AMT 14 (2021),
doi:10.23719/1522388 (PurpleAir vs FRM/FEM, ~12,000 24-h averages across the US).
Download it from the DOI landing page, export the relevant sheet to CSV, then e.g.

  python experiments/fit_lowcost.py --csv purpleair_frm.csv \
      --ref FRM_PM25 --raw PA_cf1 --rh RH --sensor site_id --time date --block 7

(column names above are illustrative: check the header of the file you downloaded).
`--block` is the number of consecutive samples per sensor used to measure the offset
drift between blocks (e.g. 7 daily samples -> weekly drift).

Self-test without data
----------------------
  python experiments/fit_lowcost.py --synthetic
generates data with known parameters (a0=1.4, a_rh=0.6, sigma0=1.5, kappa=0.12,
sigma_b=0.5 per 24-sample block) and
checks that they are recovered.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aqm.calibration import fit_collocation, synthetic_collocation  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv")
    ap.add_argument("--ref")
    ap.add_argument("--raw")
    ap.add_argument("--rh")
    ap.add_argument("--sensor", default=None)
    ap.add_argument("--time", default=None)
    ap.add_argument("--block", type=int, default=24)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="results/lowcost_fit.json")
    args = ap.parse_args()
    if args.synthetic:
        df = synthetic_collocation()
        res = fit_collocation(df, "ref", "raw", "rh", "sensor", "t", block=24)
        res["_truth"] = dict(a0=1.4, a_rh=0.6, sigma0=1.5, kappa=0.12, sigma_b_per_block=0.5)
    else:
        if not (args.csv and args.ref and args.raw and args.rh):
            ap.error("--csv, --ref, --raw and --rh are required unless --synthetic")
        df = pd.read_csv(args.csv)
        res = fit_collocation(df, args.ref, args.raw, args.rh, args.sensor, args.time, block=args.block)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    show = {k: v for k, v in res.items() if not k.startswith("_bins")}
    print(json.dumps(show, indent=2))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        c, v = map(np.asarray, res["_bins"])
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        ax.plot(c, np.sqrt(v), "o", label="binned residual std")
        cc = np.linspace(0, c.max() * 1.05, 100)
        ax.plot(cc, np.sqrt(res["sigma0"] ** 2 + (res["kappa"] * cc) ** 2), label=r"$\sqrt{\sigma_0^2+\kappa^2 c^2}$")
        ax.set_xlabel(r"Reference PM$_{2.5}$ ($\mu$g/m$^3$)")
        ax.set_ylabel(r"Residual std ($\mu$g/m$^3$)")
        ax.legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.splitext(args.out)[0] + "_noise.png", dpi=200)
    except Exception as exc:
        print("plot skipped:", exc)


if __name__ == "__main__":
    main()
