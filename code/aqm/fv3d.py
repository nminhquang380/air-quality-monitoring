"""Ground-truth generator: 3D finite-volume advection-diffusion solver (Eq. (1)).

Deliberately different from the inversion operator (`aqm.dispersion`):
* height-dependent wind speed (power law) and directional veer with height,
* height-dependent vertical diffusivity K_z(z) (Monin-Obukhov-free neutral profile),
* dry deposition at the ground (v_d), zero flux at the mixing height,
* time-varying inflow background on the upwind lateral boundaries,
* second-order MUSCL advection with a minmod limiter (positivity-preserving).

Follows the modelling choices of Hosseini & Stockie, Comput. Fluids 154, 2017
(3D ADE with height-dependent advection/diffusion and deposition), in a
simplified explicit form adequate for district scale and tens of minutes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import RegularGridInterpolator


@dataclass
class Grid3D:
    Lx: float = 2000.0
    Ly: float = 2000.0
    H: float = 300.0          # mixing height z_mix (m)
    nx: int = 40
    ny: int = 40
    nz: int = 20

    @property
    def dx(self):
        return self.Lx / self.nx

    @property
    def dy(self):
        return self.Ly / self.ny

    @property
    def dz(self):
        return self.H / self.nz

    @property
    def xc(self):
        return (np.arange(self.nx) + 0.5) * self.dx

    @property
    def yc(self):
        return (np.arange(self.ny) + 0.5) * self.dy

    @property
    def zc(self):
        return (np.arange(self.nz) + 0.5) * self.dz


@dataclass
class Meteo:
    """Wind and turbulence for one decision step."""
    speed_ref: float = 4.0        # m/s at z_ref
    dir_ref: float = 0.0          # math bearing (rad), blowing towards
    z_ref: float = 10.0
    alpha: float = 0.25           # power-law exponent (urban, neutral)
    veer_per_100m: float = np.deg2rad(5.0)
    u_star: float = 0.4           # friction velocity (m/s)
    Kh: float = 15.0              # horizontal eddy diffusivity (m^2/s)
    Kz_min: float = 0.5


def wind_profile(z, met: Meteo):
    spd = met.speed_ref * np.maximum(z, 1.0) ** met.alpha / met.z_ref ** met.alpha
    ang = met.dir_ref + met.veer_per_100m * (z - met.z_ref) / 100.0
    return spd * np.cos(ang), spd * np.sin(ang)


def kz_profile(z, H, met: Meteo, kappa=0.4):
    # neutral boundary-layer K-profile: kappa u* z (1 - z/H)^2
    return np.maximum(kappa * met.u_star * z * (1 - z / H) ** 2, met.Kz_min)


def _minmod(a, b):
    return np.where(a * b > 0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)


def _flux_div(c, u, cin_lo, cin_hi, axis, h):
    """Divergence of the advective flux along `axis` with a MUSCL/minmod scheme.

    u has shape (1,1,nz) (velocity component along `axis`, constant in x,y);
    cin_lo / cin_hi are the inflow boundary values (shape of a slab normal to axis).
    Outflow boundaries use zero-gradient ghost cells.
    """
    c = np.moveaxis(c, axis, 0)
    lo = np.expand_dims(cin_lo, 0)
    hi = np.expand_dims(cin_hi, 0)
    pos = (u > 0)
    g_lo = np.where(pos, lo, c[:1])
    g_hi = np.where(pos, c[-1:], hi)
    ce = np.concatenate([g_lo, g_lo, c, g_hi, g_hi], axis=0)        # n + 4
    d = np.diff(ce, axis=0)                                          # n + 3
    slope = _minmod(d[:-1], d[1:])                                   # cells 1..n+2 (n + 2)
    cl = ce[1:-2] + 0.5 * slope[:-1]                                 # left state at faces 0..n
    cr = ce[2:-1] - 0.5 * slope[1:]                                  # right state at faces 0..n
    F = np.where(pos, u * cl, u * cr)                                # n + 1 faces
    div = (F[1:] - F[:-1]) / h
    return np.moveaxis(div, 0, axis)


@dataclass
class Source:
    x: float
    y: float
    z: float
    rate: callable            # rate(t_seconds) -> ug/s


@dataclass
class FV3DSolver:
    grid: Grid3D = field(default_factory=Grid3D)
    v_d: float = 0.002          # dry deposition velocity (m/s), PM2.5 order of mm/s
    lam: float = 0.0            # first-order loss (1/s)
    cfl: float = 0.4

    def __post_init__(self):
        g = self.grid
        self.c = np.zeros((g.nx, g.ny, g.nz))
        self.t = 0.0

    def set_initial(self, c0: np.ndarray | float):
        self.c = np.broadcast_to(np.asarray(c0, float), self.c.shape).copy()

    def _stable_dt(self, met: Meteo):
        g = self.grid
        ux, uy = wind_profile(g.zc, met)
        kz = kz_profile(np.arange(1, g.nz) * g.dz, g.H, met)
        lim = [g.dx / (np.abs(ux).max() + 1e-9), g.dy / (np.abs(uy).max() + 1e-9),
               g.dx ** 2 / (4 * met.Kh), g.dz ** 2 / (2 * kz.max() + 1e-9)]
        return self.cfl * min(lim)

    def step(self, duration: float, met: Meteo, sources: list[Source], c_in: float | callable = 0.0):
        """Advance by `duration` seconds with constant meteorology.

        c_in : inflow background concentration on upwind lateral boundaries,
               either a scalar or a function (x, y, z) -> value.
        """
        g = self.grid
        dt_max = self._stable_dt(met)
        n = int(np.ceil(duration / dt_max))
        dt = duration / n
        ux, uy = wind_profile(g.zc, met)               # (nz,)
        ux = ux[None, None, :]
        uy = uy[None, None, :]
        kz_face = kz_profile(np.arange(1, g.nz) * g.dz, g.H, met)[None, None, :]
        # inflow boundary values
        if callable(c_in):
            X, Y, Z = np.meshgrid(g.xc, g.yc, g.zc, indexing="ij")
            cin_xm = c_in(np.full((g.ny, g.nz), 0.0), Y[0], Z[0])
            cin_xp = c_in(np.full((g.ny, g.nz), g.Lx), Y[0], Z[0])
            cin_ym = c_in(X[:, 0], np.full((g.nx, g.nz), 0.0), Z[:, 0])
            cin_yp = c_in(X[:, 0], np.full((g.nx, g.nz), g.Ly), Z[:, 0])
        else:
            cin_xm = cin_xp = np.full((g.ny, g.nz), float(c_in))
            cin_ym = cin_yp = np.full((g.nx, g.nz), float(c_in))
        # source cell indices
        vol = g.dx * g.dy * g.dz
        src_idx = []
        for s in sources:
            i = int(np.clip(s.x // g.dx, 0, g.nx - 1))
            j = int(np.clip(s.y // g.dy, 0, g.ny - 1))
            k = int(np.clip(s.z // g.dz, 0, g.nz - 1))
            src_idx.append((i, j, k, s.rate))
        for _ in range(n):
            c = self.c
            # --- advection: MUSCL (minmod-limited) upwind, inflow ghost cells ---
            dc = -_flux_div(c, ux, cin_xm, cin_xp, axis=0, h=g.dx) \
                 - _flux_div(c, uy, cin_ym, cin_yp, axis=1, h=g.dy)
            # --- horizontal diffusion (zero-gradient lateral) ---
            cpx = np.concatenate([c[:1], c, c[-1:]], axis=0)
            cpy = np.concatenate([c[:, :1], c, c[:, -1:]], axis=1)
            dc += met.Kh * ((cpx[2:] - 2 * c + cpx[:-2]) / g.dx ** 2 + (cpy[:, 2:] - 2 * c + cpy[:, :-2]) / g.dy ** 2)
            # --- vertical diffusion with deposition at z=0, zero flux at H ---
            Fz = -kz_face * (c[:, :, 1:] - c[:, :, :-1]) / g.dz     # upward flux at interior faces
            Fz = np.concatenate([-self.v_d * c[:, :, :1], Fz, np.zeros_like(c[:, :, :1])], axis=2)
            dc += -(Fz[:, :, 1:] - Fz[:, :, :-1]) / g.dz
            dc -= self.lam * c
            for i, j, k, rate in src_idx:
                dc[i, j, k] += rate(self.t) / vol
            self.c = np.maximum(c + dt * dc, 0.0)
            self.t += dt
        return self.c

    def sample(self, pts: np.ndarray) -> np.ndarray:
        """Trilinear interpolation of the current field at points (P, 3)."""
        g = self.grid
        f = RegularGridInterpolator((g.xc, g.yc, g.zc), self.c, bounds_error=False, fill_value=None)
        p = np.atleast_2d(pts).copy()
        p[:, 0] = np.clip(p[:, 0], g.xc[0], g.xc[-1])
        p[:, 1] = np.clip(p[:, 1], g.yc[0], g.yc[-1])
        p[:, 2] = np.clip(p[:, 2], g.zc[0], g.zc[-1])
        return f(p)
