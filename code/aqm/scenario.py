"""Scenario bank: ground-truth fields precomputed with the 3D FV solver.

Running the FV solver inside the RL loop would dominate training time, so each
scenario (sources, strength profiles, wind, background) is simulated once and the
fields are stored on the full FV grid at every decision step.  The environment and
the dataset builder then sample from the bank.  Generation is embarrassingly
parallel (`workers`), which is where a many-core server helps most.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .config import Config
from .fv3d import FV3DSolver, Grid3D, Meteo, Source


def candidates(cfg: Config):
    d = cfg.domain
    xs = np.linspace(d.cand_margin, d.Lx - d.cand_margin, d.n_cand_side)
    ys = np.linspace(d.cand_margin, d.Ly - d.cand_margin, d.n_cand_side)
    xy = np.array([(x, y) for x in xs for y in ys])
    # fixed per-site emitter height (inventory-known): ground sources and elevated stacks; independent of scenario seeds
    r = np.random.default_rng(12345)
    stack = r.random(len(xy)) < d.stack_frac
    h = np.where(stack, r.uniform(d.stack_h_min, d.stack_h_max, len(xy)), d.cand_height)
    return np.column_stack([xy, h])


def _rate_fn(base, amp, period, phase):
    return lambda t: base * (1 + amp * np.sin(2 * np.pi * t / period + phase))


def simulate_scenario(args):
    cfg, seed = args
    rng = np.random.default_rng(seed)
    d, s = cfg.domain, cfg.scen
    cand = candidates(cfg)
    K = int(rng.integers(s.K_min, s.K_max + 1))
    idx = np.sort(rng.choice(len(cand), K, replace=False))
    base = rng.uniform(s.rate_min, s.rate_max, K)
    period = rng.uniform(1800, 5400, K)
    phase = rng.uniform(0, 2 * np.pi, K)
    srcs = [Source(*cand[i], rate=_rate_fn(base[k], s.diurnal_amp, period[k], phase[k]))
            for k, i in enumerate(idx)]
    n_tot = s.spinup + s.T
    wmean = rng.uniform(s.wind_mean_min, s.wind_mean_max)
    speed = np.clip(wmean + np.cumsum(rng.normal(0, 0.15, n_tot)), 1.5, 9.0)
    direc = rng.uniform(0, 2 * np.pi) + np.cumsum(rng.normal(0, np.deg2rad(s.wind_dir_rw_deg), n_tot))
    bg = rng.uniform(s.bg_min, s.bg_max)
    grad = rng.normal(0, 1.5, 2)
    g = Grid3D(Lx=d.Lx, Ly=d.Ly, H=d.zmix, nx=d.nx, ny=d.nx, nz=d.nz_fv)

    def c_in(x, y, z):
        return bg + grad[0] * (np.asarray(x) / d.Lx - 0.5) + grad[1] * (np.asarray(y) / d.Ly - 0.5)
    sol = FV3DSolver(grid=g, v_d=s.v_d)
    sol.set_initial(bg)
    fields = np.zeros((s.T, g.nx, g.ny, g.nz), np.float32)
    rates = np.zeros((len(cand), s.T), np.float32)
    for n in range(n_tot):
        met = Meteo(speed_ref=speed[n], dir_ref=direc[n], u_star=s.u_star, Kh=s.Kh)
        sol.step(s.dt, met, srcs, c_in)
        if n >= s.spinup:
            k = n - s.spinup
            fields[k] = sol.c
            tm = (n + 0.5) * s.dt
            for j, i in enumerate(idx):
                rates[i, k] = srcs[j].rate(tm)
    return dict(seed=seed, fields=fields, rates=rates, active=idx, base=base,
                speed=speed[s.spinup:].astype(np.float32), direc=direc[s.spinup:].astype(np.float32),
                bg=np.float32(bg))


def build_bank(cfg: Config, seeds, path, workers=1, verbose=True):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    jobs = [(cfg, int(s)) for s in seeds]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(simulate_scenario, jobs, chunksize=max(1, len(jobs) // (4 * workers))))
    else:
        res = [simulate_scenario(j) for j in jobs]
    np.savez_compressed(
        path,
        fields=np.stack([r["fields"] for r in res]),
        rates=np.stack([r["rates"] for r in res]),
        speed=np.stack([r["speed"] for r in res]),
        direc=np.stack([r["direc"] for r in res]),
        bg=np.array([r["bg"] for r in res]),
        seeds=np.array([r["seed"] for r in res]),
        active=np.array([np.pad(r["active"], (0, 16 - len(r["active"])), constant_values=-1) for r in res]),
    )
    if verbose:
        print(f"saved {len(res)} scenarios to {path}")
    return path


class Bank:
    def __init__(self, path, cfg: Config):
        z = np.load(path)
        self.fields, self.rates = z["fields"], z["rates"]
        self.speed, self.direc, self.bg = z["speed"], z["direc"], z["bg"]
        self.active = [a[a >= 0] for a in z["active"]]
        self.cfg = cfg
        d = cfg.domain
        self.g = Grid3D(Lx=d.Lx, Ly=d.Ly, H=d.zmix, nx=d.nx, ny=d.nx, nz=d.nz_fv)
        self.cand = candidates(cfg)

    def __len__(self):
        return len(self.fields)

    def sample_field(self, j, k, pts):
        """Trilinear interpolation of scenario j at step k at points (P,3)."""
        from scipy.interpolate import RegularGridInterpolator
        g = self.g
        f = RegularGridInterpolator((g.xc, g.yc, g.zc), self.fields[j, k], bounds_error=False, fill_value=None)
        p = np.atleast_2d(pts).copy()
        p[:, 0] = np.clip(p[:, 0], g.xc[0], g.xc[-1])
        p[:, 1] = np.clip(p[:, 1], g.yc[0], g.yc[-1])
        p[:, 2] = np.clip(p[:, 2], g.zc[0], g.zc[-1])
        return f(p)
