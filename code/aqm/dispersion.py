"""Inversion-side forward model: 3D Gaussian puff with ground and mixing-height reflection.

This is the *coarse* operator used to build the sensitivity matrices G_{t,tau}
of Eq. (4) in the paper.  Ground truth is produced by a different solver
(`aqm.fv3d`), so that inversion never uses the generating model (no inverse crime).

Conventions
-----------
* Coordinates in metres, x east, y north, z up (z = 0 is the ground).
* Wind is given per decision step as (speed [m/s], direction [rad]), where the
  direction is the *bearing the wind blows towards*, measured from +x
  counter-clockwise (math convention).  Use `met_to_math_dir` for
  meteorological "from" directions in degrees.
* Emission rates in ug/s, concentrations in ug/m^3.

References: Stockie, SIAM Rev. 53(2), 2011 (Gaussian plume/puff and reflection);
McElroy-Pooler urban dispersion coefficients as tabulated by Briggs (1973).
"""
from __future__ import annotations

import numpy as np

# Briggs (1973) urban dispersion coefficients (McElroy-Pooler fit), d in metres.
# Each entry: (sigma_y(d), sigma_z(d)).
_URBAN = {
    "A": (lambda d: 0.32 * d / np.sqrt(1 + 0.0004 * d), lambda d: 0.24 * d * np.sqrt(1 + 0.001 * d)),
    "B": (lambda d: 0.32 * d / np.sqrt(1 + 0.0004 * d), lambda d: 0.24 * d * np.sqrt(1 + 0.001 * d)),
    "C": (lambda d: 0.22 * d / np.sqrt(1 + 0.0004 * d), lambda d: 0.20 * d),
    "D": (lambda d: 0.16 * d / np.sqrt(1 + 0.0004 * d), lambda d: 0.14 * d / np.sqrt(1 + 0.0003 * d)),
    "E": (lambda d: 0.11 * d / np.sqrt(1 + 0.0004 * d), lambda d: 0.08 * d / np.sqrt(1 + 0.0015 * d)),
    "F": (lambda d: 0.11 * d / np.sqrt(1 + 0.0004 * d), lambda d: 0.08 * d / np.sqrt(1 + 0.0015 * d)),
}


def met_to_math_dir(from_deg: np.ndarray | float) -> np.ndarray:
    """Convert meteorological wind direction (blowing FROM, deg clockwise from N)
    to the math bearing (blowing TOWARDS, rad counter-clockwise from +x)."""
    to_deg = (np.asarray(from_deg, dtype=float) + 180.0) % 360.0
    return np.deg2rad(90.0 - to_deg)


def urban_sigmas(d: np.ndarray, stability: str = "D", sigma0: float = 5.0, scale: float = 1.0):
    """Horizontal and vertical spread after travel distance d (m).

    sigma0 is the initial source size added in quadrature, which keeps the
    puff finite at d -> 0.  `scale` multiplies the Briggs coefficients (effective
    eddy-diffusion calibration against the coarse-grid reference solver).
    """
    fy, fz = _URBAN[stability.upper()]
    d = np.maximum(np.asarray(d, dtype=float), 0.0)
    sy = np.sqrt((scale * fy(d)) ** 2 + sigma0 ** 2)
    sz = np.sqrt((scale * fz(d)) ** 2 + sigma0 ** 2)
    return sy, sz


def _vertical_kernel(z, z0, sz, zmix, n_images: int = 2):
    """Sum of Gaussian images enforcing zero flux at z=0 and z=zmix."""
    out = np.zeros(np.broadcast(z, z0, sz).shape)
    for m in range(-n_images, n_images + 1):
        shift = 2.0 * m * zmix
        out = out + np.exp(-((z - z0 + shift) ** 2) / (2 * sz ** 2))
        out = out + np.exp(-((z + z0 + shift) ** 2) / (2 * sz ** 2))
    return out / (np.sqrt(2 * np.pi) * sz)


def puff_concentration(rec, src, dx_adv, dy_adv, travel, stability="D", zmix=1000.0,
                       sigma0=5.0, mass=1.0, scale=1.0):
    """Concentration of a puff of `mass` released at `src` after it has been
    advected by (dx_adv, dy_adv) along a path of length `travel`.

    rec : (R, 3) receptor positions; src : (3,) source position.
    dx_adv, dy_adv, travel : scalars or arrays broadcastable over puffs (P,).
    Returns (R, P) or (R,) concentrations.
    """
    rec = np.atleast_2d(rec)
    dx_adv = np.atleast_1d(dx_adv)[None, :]
    dy_adv = np.atleast_1d(dy_adv)[None, :]
    travel = np.atleast_1d(travel)[None, :]
    sy, sz = urban_sigmas(travel, stability, sigma0, scale)
    cx = src[0] + dx_adv
    cy = src[1] + dy_adv
    rx = rec[:, 0:1] - cx
    ry = rec[:, 1:2] - cy
    horiz = np.exp(-(rx ** 2 + ry ** 2) / (2 * sy ** 2)) / (2 * np.pi * sy ** 2)
    vert = _vertical_kernel(rec[:, 2:3], src[2], sz, zmix)
    return mass * horiz * vert


class PuffOperator:
    """Builds the block lower-triangular sensitivity G_{t,tau} for a window.

    Parameters
    ----------
    candidates : (Nc, 3) candidate source positions.
    dt : decision interval Delta_tau (s).
    wind_speed, wind_dir : arrays (T,) of the domain-mean wind per step
        (speed m/s, math bearing rad).  Step tau covers [tau*dt, (tau+1)*dt).
    stability : Pasquill class for the urban sigmas.
    n_sub : sub-puffs per step that discretize a continuous release.
    """

    def __init__(self, candidates, dt, wind_speed, wind_dir, stability="D",
                 zmix=1000.0, sigma0=5.0, n_sub=4, sigma_scale=1.0):
        self.sigma_scale = sigma_scale
        self.cand = np.asarray(candidates, float)
        self.dt = float(dt)
        self.ws = np.asarray(wind_speed, float)
        self.wd = np.asarray(wind_dir, float)
        self.stab = stability
        self.zmix = zmix
        self.sigma0 = sigma0
        self.n_sub = n_sub
        # cumulative displacement at step boundaries: X[k] = position offset at time k*dt
        ux = self.ws * np.cos(self.wd)
        uy = self.ws * np.sin(self.wd)
        self._X = np.concatenate([[0.0], np.cumsum(ux * self.dt)])
        self._Y = np.concatenate([[0.0], np.cumsum(uy * self.dt)])
        self._S = np.concatenate([[0.0], np.cumsum(self.ws * self.dt)])

    def _offset(self, t_sec):
        """Interpolate cumulative displacement/travel at arbitrary times."""
        grid = np.arange(len(self._X)) * self.dt
        return (np.interp(t_sec, grid, self._X), np.interp(t_sec, grid, self._Y),
                np.interp(t_sec, grid, self._S))

    def block(self, receptors, t_obs: float, tau: int):
        """G block (R, Nc): response at time t_obs (s) to unit-rate emission
        during step tau (i.e. mass dt per candidate)."""
        rec = np.atleast_2d(receptors)
        t0 = tau * self.dt
        if t_obs <= t0:
            return np.zeros((rec.shape[0], self.cand.shape[0]))
        # sub-puff release times inside [t0, min(t0+dt, t_obs))
        t_end = min(t0 + self.dt, t_obs)
        rel = t0 + (np.arange(self.n_sub) + 0.5) * (t_end - t0) / self.n_sub
        Xo, Yo, So = self._offset(np.array([t_obs]))
        Xr, Yr, Sr = self._offset(rel)
        dxa, dya, trav = Xo - Xr, Yo - Yr, So - Sr
        mass = (t_end - t0) / self.n_sub
        G = np.zeros((rec.shape[0], self.cand.shape[0]))
        for k, src in enumerate(self.cand):
            G[:, k] = puff_concentration(rec, src, dxa, dya, trav, self.stab, self.zmix,
                                         self.sigma0, mass, self.sigma_scale).sum(axis=1)
        return G

    def window_matrix(self, rows, t_obs_list, taus):
        """Stack the full window operator.

        rows : list over observation times of (R_i, 3) receptor arrays (already
               path-averaged rows are handled by `path_rows`).
        t_obs_list : observation times (s), one per entry in rows.
        taus : emission step indices in the window (unknown columns).
        Returns A of shape (sum R_i, Nc * len(taus)) with column order
        [tau_0 candidates, tau_1 candidates, ...].
        """
        blocks = []
        for rec, to in zip(rows, t_obs_list):
            blocks.append(np.hstack([self.block(rec, to, tau) for tau in taus]))
        return np.vstack(blocks)


def steady_plume(rec, src, speed, direction, stability="D", zmix=1000.0, sigma0=5.0):
    """Steady Gaussian plume per unit emission rate (s/m^3), used by the CRB code."""
    rec = np.atleast_2d(rec)
    c, s = np.cos(direction), np.sin(direction)
    dx = rec[:, 0] - src[0]
    dy = rec[:, 1] - src[1]
    xd = c * dx + s * dy          # downwind
    yc = -s * dx + c * dy         # crosswind
    out = np.zeros(rec.shape[0])
    m = xd > 0
    sy, sz = urban_sigmas(xd[m], stability, sigma0)
    out[m] = (np.exp(-yc[m] ** 2 / (2 * sy ** 2)) / (np.sqrt(2 * np.pi) * sy * speed)
              * _vertical_kernel(rec[m, 2], src[2], sz, zmix))
    return out
