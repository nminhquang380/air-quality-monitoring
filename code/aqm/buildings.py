"""2.5D building map and deterministic line-of-sight test (Section III-C).

Synthetic urban layouts follow the statistical description of ITU-R Rec. P.1410:
  alpha : ratio of built-up land area to total land area
  beta  : mean number of buildings per km^2
  gamma : scale of the Rayleigh distribution of building heights (m)
Buildings are squares of side 1000*sqrt(alpha/beta) m on a regular grid of pitch
1000/sqrt(beta) m.  A real district can replace this by rasterising a building
footprint/height layer (e.g. OpenStreetMap or a city 3D model) into `heights`.

LoS between two points holds iff no building top lies above the straight segment
at any sample point inside a footprint (sampling step `ds`).
"""
from __future__ import annotations

import numpy as np


class BuildingMap:
    def __init__(self, Lx, Ly, alpha=0.3, beta=500.0, gamma=15.0, seed=0, keepout=()):
        rng = np.random.default_rng(seed)
        self.pitch = 1000.0 / np.sqrt(beta)
        self.side = 1000.0 * np.sqrt(alpha / beta)
        self.nx = int(np.ceil(Lx / self.pitch))
        self.ny = int(np.ceil(Ly / self.pitch))
        self.heights = rng.rayleigh(gamma, (self.nx, self.ny))
        self.off = (self.pitch - self.side) / 2.0           # footprint centred in its cell
        for (x, y, r) in keepout:                            # e.g. open space around BS sites
            ix = np.arange(self.nx)
            iy = np.arange(self.ny)
            cx = (ix + 0.5) * self.pitch
            cy = (iy + 0.5) * self.pitch
            m = (cx[:, None] - x) ** 2 + (cy[None, :] - y) ** 2 <= r ** 2
            self.heights[m] = 0.0

    def height_at(self, x, y):
        """Building height at (x, y); 0 in streets or outside footprints."""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        ix = np.clip((x // self.pitch).astype(int), 0, self.nx - 1)
        iy = np.clip((y // self.pitch).astype(int), 0, self.ny - 1)
        lx = x - ix * self.pitch
        ly = y - iy * self.pitch
        inside = (lx >= self.off) & (lx <= self.off + self.side) & (ly >= self.off) & (ly <= self.off + self.side)
        return np.where(inside, self.heights[ix, iy], 0.0)

    def los(self, p, q, ds=5.0):
        """Deterministic LoS for segments p[i] -> q[i]; p, q of shape (M, 3)."""
        p = np.atleast_2d(p).astype(float)
        q = np.atleast_2d(q).astype(float)
        L = np.linalg.norm(q[:, :2] - p[:, :2], axis=1)
        n = int(np.ceil(L.max() / ds)) + 2 if len(L) else 2
        s = np.linspace(0.0, 1.0, n)[1:-1]                    # exclude end points (antenna / UAV)
        pts = p[:, None, :] + s[None, :, None] * (q - p)[:, None, :]
        h = self.height_at(pts[..., 0], pts[..., 1])
        return ~(h >= pts[..., 2]).any(axis=1)

    def clear(self, pts, clearance=5.0):
        """True where a point is at least `clearance` above any building beneath it."""
        pts = np.atleast_2d(pts)
        return pts[:, 2] >= self.height_at(pts[:, 0], pts[:, 1]) + clearance
