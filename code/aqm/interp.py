"""Ordinary Kriging of Eq. (7) on the receptor lattice (flight levels + ground level).

Exponential covariance with anisotropic distance (vertical distances scaled by
`z_aniso`, since concentrations change faster with height than horizontally),
sill estimated from the data, nugget from the sensor noise.  Returns the
interpolated field and the Kriging (prediction) variance per lattice node.
"""
from __future__ import annotations

import numpy as np


def lattice(Lx, Ly, n, levels):
    xs = (np.arange(n) + 0.5) * Lx / n
    ys = (np.arange(n) + 0.5) * Ly / n
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    pts = [np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z)]) for z in levels]
    return np.vstack(pts)            # (len(levels)*n*n, 3), level-major


def ordinary_kriging(obs_pts, obs_val, obs_var, grid_pts, length=400.0, z_aniso=5.0,
                     prior_mean=None, prior_var=25.0):
    """Returns (mean, variance) at grid_pts.  With no observations the prior is returned."""
    G = grid_pts.shape[0]
    if obs_pts is None or len(obs_val) == 0:
        m = np.full(G, prior_mean if prior_mean is not None else 0.0)
        return m, np.full(G, prior_var)
    X = np.asarray(obs_pts, float)
    y = np.asarray(obs_val, float)
    nug = np.asarray(obs_var, float)
    sill = max(np.var(y), 1.0) if len(y) > 2 else prior_var

    def dist(A, B):
        A = A * np.array([1, 1, z_aniso])
        B = B * np.array([1, 1, z_aniso])
        return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    n = len(y)
    K = sill * np.exp(-dist(X, X) / length) + np.diag(nug + 1e-6)
    k = sill * np.exp(-dist(X, grid_pts) / length)         # (n, G)
    A = np.zeros((n + 1, n + 1))
    A[:n, :n] = K
    A[:n, n] = 1.0
    A[n, :n] = 1.0
    rhs = np.vstack([k, np.ones((1, G))])
    w = np.linalg.solve(A, rhs)                             # (n+1, G)
    mean = w[:n].T @ y
    var = sill - (w[:n] * k).sum(0) - w[n]
    return mean, np.maximum(var, 1e-6)
