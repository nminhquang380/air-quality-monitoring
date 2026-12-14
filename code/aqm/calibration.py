"""Fit the measurement model of Eq. (6) to co-location data (low-cost sensor vs reference).

Two correction forms are fitted and compared by K-fold cross-validated RMSE:

  additive-RH (Barkjohn et al., AMT 14, 2021 form):   ref ~ b0 + b1*raw + b2*RH
  multiplicative gain (paper Eq. (5)):                 raw ~ a0*(1 + a_rh*(RH/100)^2)*ref + o

From the residuals of the chosen correction we estimate
  sigma0, kappa : var(resid | ref) ~ sigma0^2 + kappa^2 * ref^2   (binned regression)
  sigma_b       : std of increments of the per-sensor mean residual over blocks of
                  `block` samples (offset random-walk step), if a time column exists.

The input is a generic table; column names are passed by the caller, so any
co-location dataset (e.g. the EPA PurpleAir/FRM data behind Barkjohn et al.,
doi:10.23719/1522388) can be used after a light export to CSV.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


def _kfold_idx(n, k, rng):
    idx = rng.permutation(n)
    return np.array_split(idx, k)


def fit_additive(raw, rh, ref):
    X = np.column_stack([np.ones_like(raw), raw, rh])
    coef, *_ = np.linalg.lstsq(X, ref, rcond=None)
    return coef


def predict_additive(coef, raw, rh):
    return coef[0] + coef[1] * raw + coef[2] * rh


def fit_multiplicative(raw, rh, ref):
    def res(p):
        a0, arh, o = p
        return a0 * (1 + arh * (rh / 100.0) ** 2) * ref + o - raw
    sol = least_squares(res, x0=[1.0, 0.5, 0.0])
    return sol.x


def predict_multiplicative(p, raw, rh):
    a0, arh, o = p
    return (raw - o) / (a0 * (1 + arh * (rh / 100.0) ** 2))


def noise_model(ref, resid, nbins=12):
    """Fit var(resid) = sigma0^2 + kappa^2 ref^2 on quantile bins of ref."""
    q = np.quantile(ref, np.linspace(0, 1, nbins + 1))
    centers, var = [], []
    for lo, hi in zip(q[:-1], q[1:]):
        m = (ref >= lo) & (ref <= hi)
        if m.sum() >= 10:
            centers.append(np.median(ref[m]))
            var.append(np.var(resid[m]))
    centers, var = np.asarray(centers), np.asarray(var)
    X = np.column_stack([np.ones_like(centers), centers ** 2])
    coef, *_ = np.linalg.lstsq(X, var, rcond=None)
    s0sq, k2 = max(coef[0], 1e-6), max(coef[1], 0.0)
    return float(np.sqrt(s0sq)), float(np.sqrt(k2)), (centers, var)


def _remove_block_means(df, resid, sensor_col, time_col, block):
    out = np.full(len(resid), np.nan)
    d = df.reset_index(drop=True).assign(_r=resid, _i=np.arange(len(resid)))
    if time_col is not None:
        d = d.sort_values(time_col)
    groups = d.groupby(sensor_col) if sensor_col else [(None, d)]
    for _, g in groups:
        r = g["_r"].to_numpy()
        idx = g["_i"].to_numpy()
        nb = len(r) // block
        if nb < 1:
            continue
        blk = r[: nb * block].reshape(nb, block)
        out[idx[: nb * block]] = (blk - blk.mean(axis=1, keepdims=True)).ravel()
    return out


def drift_std(df, resid, sensor_col, time_col, block):
    """Offset random-walk step between consecutive blocks.

    var(diff of block means) = sigma_b^2 + 2 * var(noise) / block, so the noise
    contribution is subtracted (assumes white noise within a block)."""
    out, noise_var = [], []
    d = df.assign(_r=resid)
    if time_col is not None:
        d = d.sort_values(time_col)
    groups = d.groupby(sensor_col) if sensor_col else [(None, d)]
    for _, g in groups:
        r = g["_r"].to_numpy()
        nb = len(r) // block
        if nb < 3:
            continue
        blk = r[: nb * block].reshape(nb, block)
        means = blk.mean(axis=1)
        out.append(np.diff(means))
        noise_var.append(blk.var(axis=1, ddof=1).mean())
    if not out:
        return float("nan")
    v = np.var(np.concatenate(out)) - 2.0 * float(np.mean(noise_var)) / block
    return float(np.sqrt(max(v, 0.0)))


def fit_collocation(df: pd.DataFrame, ref_col: str, raw_col: str, rh_col: str,
                    sensor_col: str | None = None, time_col: str | None = None,
                    block: int = 24, kfold: int = 5, seed: int = 0) -> dict:
    d = df[[c for c in [ref_col, raw_col, rh_col, sensor_col, time_col] if c]].dropna()
    d = d[(d[ref_col] > 0) & (d[raw_col] > 0) & (d[rh_col].between(0, 100))]
    ref, raw, rh = (d[c].to_numpy(float) for c in (ref_col, raw_col, rh_col))
    rng = np.random.default_rng(seed)
    folds = _kfold_idx(len(ref), kfold, rng)
    rmse = {"additive": [], "multiplicative": []}
    for f in folds:
        tr = np.setdiff1d(np.arange(len(ref)), f)
        ca = fit_additive(raw[tr], rh[tr], ref[tr])
        cm = fit_multiplicative(raw[tr], rh[tr], ref[tr])
        rmse["additive"].append(np.sqrt(np.mean((predict_additive(ca, raw[f], rh[f]) - ref[f]) ** 2)))
        rmse["multiplicative"].append(np.sqrt(np.mean((predict_multiplicative(cm, raw[f], rh[f]) - ref[f]) ** 2)))
    ca = fit_additive(raw, rh, ref)
    cm = fit_multiplicative(raw, rh, ref)
    raw_rmse = float(np.sqrt(np.mean((raw - ref) ** 2)))
    best = min(rmse, key=lambda k: np.mean(rmse[k]))
    corr = predict_additive(ca, raw, rh) if best == "additive" else predict_multiplicative(cm, raw, rh)
    resid = corr - ref
    if sensor_col or time_col:
        # remove the slowly drifting offset (per-sensor block means) before fitting
        # the white-noise model; ddof correction block/(block-1)
        detr = _remove_block_means(d, resid, sensor_col, time_col, block) * np.sqrt(block / (block - 1))
        s0, kap, bins = noise_model(ref[np.isfinite(detr)], detr[np.isfinite(detr)])
    else:
        s0, kap, bins = noise_model(ref, resid)
    sb = drift_std(d, resid, sensor_col, time_col, block) if (sensor_col or time_col) else float("nan")
    return {
        "n": int(len(ref)),
        "raw_rmse": raw_rmse,
        "raw_mean_bias_pct": float(100 * np.mean(raw - ref) / np.mean(ref)),
        "cv_rmse_additive": float(np.mean(rmse["additive"])),
        "cv_rmse_multiplicative": float(np.mean(rmse["multiplicative"])),
        "selected": best,
        "additive_coef_b0_b1_b2": [float(x) for x in ca],
        "multiplicative_a0_arh_offset": [float(x) for x in cm],
        "sigma0": s0,
        "kappa": kap,
        "sigma_b_per_block": sb,
        "block": block,
        "_bins": [list(map(float, bins[0])), list(map(float, bins[1]))],
    }


def synthetic_collocation(n_sensors=5, n_per=2000, seed=1, a0=1.4, a_rh=0.6, sigma0=1.5,
                          kappa=0.12, sigma_b=0.5):
    """Synthetic co-location data with known parameters (self-test)."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sensors):
        ref = rng.gamma(2.0, 6.0, n_per)
        rh = np.clip(rng.normal(60, 18, n_per), 5, 98)
        b = np.cumsum(rng.normal(0, sigma_b, n_per // 24 + 1)).repeat(24)[:n_per]
        noise = rng.normal(0, np.sqrt(sigma0 ** 2 + (kappa * ref) ** 2))
        raw = a0 * (1 + a_rh * (rh / 100) ** 2) * (ref + b + noise)
        rows.append(pd.DataFrame({"sensor": s, "t": np.arange(n_per), "ref": ref, "raw": raw, "rh": rh}))
    return pd.concat(rows, ignore_index=True)


def rotorwash_windows(body: np.ndarray, boom: np.ndarray, windows=(1, 2, 5, 10, 20, 30, 60)):
    """Agreement between body- and boom-mounted series (1 Hz) vs averaging window.

    Returns list of (window_s, R^2, normalized RMSD).  The smallest window whose
    R^2 reaches a target is a data-driven choice of T_a.
    """
    out = []
    body = np.asarray(body, float)
    boom = np.asarray(boom, float)
    m = np.isfinite(body) & np.isfinite(boom)
    body, boom = body[m], boom[m]
    for w in windows:
        nb = len(body) // w
        if nb < 5:
            continue
        a = body[: nb * w].reshape(nb, w).mean(1)
        b = boom[: nb * w].reshape(nb, w).mean(1)
        r = np.corrcoef(a, b)[0, 1]
        nrmsd = np.sqrt(np.mean((a - b) ** 2)) / max(np.mean(b), 1e-9)
        out.append((int(w), float(r ** 2), float(nrmsd)))
    return out
