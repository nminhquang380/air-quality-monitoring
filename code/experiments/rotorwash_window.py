"""Choose the averaging interval T_a from paired body/boom UAV sensor series.

Real data
---------
EPA data set of Aurell & Gullett, Drones 8(3):73 (2024), doi:10.23719/1530478
("Effects of UAS Rotor Wash on Air Quality Measurements", Excel file).  Export the
sheet with simultaneous body-mounted and arm/boom-mounted PM2.5 at 1 Hz, then

  python experiments/rotorwash_window.py --csv rotorwash.csv --body PM25_body --boom PM25_arm

(column names are illustrative; use the ones in the file).  The script reports R^2
and normalized RMSD between the two series after block-averaging over 1..60 s and
the smallest window reaching --target R^2.

Self-test:  python experiments/rotorwash_window.py --synthetic
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aqm.calibration import rotorwash_windows  # noqa: E402


def synthetic(n=3600, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    plume = 20 + 15 * np.sin(2 * np.pi * t / 600) ** 2 + np.convolve(rng.gamma(1, 3, n), np.ones(30) / 30, "same")
    body = plume * (1 + rng.normal(0, 0.15, n))       # rotor-wash mixing noise on the body sensor
    boom = plume * (1 + rng.normal(0, 0.10, n))
    return body, boom


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv")
    ap.add_argument("--xlsx")
    ap.add_argument("--sheet", default=0)
    ap.add_argument("--body")
    ap.add_argument("--boom")
    ap.add_argument("--target", type=float, default=0.95)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    if args.synthetic:
        body, boom = synthetic()
    else:
        df = pd.read_csv(args.csv) if args.csv else pd.read_excel(args.xlsx, sheet_name=args.sheet)
        body, boom = df[args.body].to_numpy(float), df[args.boom].to_numpy(float)
    res = rotorwash_windows(body, boom)
    print(f"{'window_s':>8} {'R2':>6} {'nRMSD':>7}")
    for w, r2, nr in res:
        print(f"{w:8d} {r2:6.3f} {nr:7.3f}")
    ok = [w for w, r2, _ in res if r2 >= args.target]
    print(f"smallest window with R2 >= {args.target}: {ok[0] if ok else 'none'} s")


if __name__ == "__main__":
    main()
