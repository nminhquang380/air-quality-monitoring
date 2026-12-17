"""Physics prior of Eq. (19) for training/online use.

`cvx`   : exact convex program (aqm.inversion.solve_window, cvxpy/Clarabel)
`fista` : fast accelerated proximal gradient on the same objective without the TV
          term (group-lasso + non-negativity on Theta, free background, ridge
          random-walk prior on offsets).  ~10-50x faster; used in the quick preset.
`none`  : zeros (ablation "no physics prior").

Inputs are the stacked window operator A (n x Nc*W, tau-major columns), readings,
noise std, frame/uav indices and background basis rows.
"""
from __future__ import annotations

import numpy as np

from .inversion import solve_window


def _design(A, obs_tau, obs_uav, Phi, W, N):
    n = A.shape[0]
    Nb = Phi.shape[1]
    Xb = np.zeros((n, Nb * W))
    for r in range(n):
        Xb[r, obs_tau[r] * Nb:(obs_tau[r] + 1) * Nb] = Phi[r]
    Xo = np.zeros((n, N * W))
    for r in range(n):
        if obs_uav[r] >= 0:
            Xo[r, obs_tau[r] * N + obs_uav[r]] = 1.0
    return Xb, Xo


def fista_prior(A, y, sigma, obs_tau, obs_uav, Phi, Nc, W, N, mu=0.3, s_scale=1e5,
                sigma_b=0.05, b0_std=1.0, iters=500, return_adj=False, We=None):
    """Accelerated proximal gradient on Theta after profiling out the nuisance terms.

    For fixed Theta the background coefficients and offsets solve a ridge problem in
    closed form, so the objective reduces to r^T M r with
    M = I - Xn (Xn^T Xn + Dn)^{-1} Xn^T, r = y_w - X_theta theta (whitened).  This keeps
    the step size set by the source operator alone (the offset prior is very stiff).
    """
    We = We or W                    # emission frames (>= W: lookback columns before the observation window)
    A = np.asarray(A) * s_scale
    w = 1.0 / np.asarray(sigma)
    Xb, Xo = _design(A, obs_tau, obs_uav, Phi, W, N)
    Xt = A * w[:, None]
    Xn = np.hstack([Xb, Xo]) * w[:, None]
    yw = y * w
    nB, nO = Xb.shape[1], Xo.shape[1]
    Dn = np.zeros((nB + nO, nB + nO))
    Dn[:nB, :nB] = 1e-6 * np.eye(nB)
    for t in range(W):
        for i in range(N):
            j = nB + t * N + i
            if t == 0:
                Dn[j, j] += 1 / b0_std ** 2
            else:
                jp = nB + (t - 1) * N + i
                Dn[np.ix_([j, jp], [j, jp])] += np.array([[1, -1], [-1, 1]]) / sigma_b ** 2
    Kn = np.linalg.solve(Xn.T @ Xn + Dn, Xn.T)                  # (nn, n)
    M = np.eye(len(y)) - Xn @ Kn
    Q = Xt.T @ M @ Xt
    b = Xt.T @ M @ yw
    if return_adj:
        # matched-filter statistic per (candidate, frame): adjoint back-projection of the whitened,
        # background/offset-projected residual, normalised by its noise std (an SNR; H3b)
        adj = (b / np.sqrt(np.maximum(np.diag(Q), 1e-12))).reshape(We, Nc).T
    Lip = 2 * np.linalg.norm(Q, 2) + 1e-12
    step = 1.0 / Lip
    nT = Xt.shape[1]
    x = np.zeros(nT)
    z = x.copy()
    tk = 1.0
    for _ in range(iters):
        g = 2 * (Q @ z - b)
        xn = z - step * g
        th = np.maximum(xn.reshape(We, Nc).T, 0.0)
        nr = np.linalg.norm(th, axis=1, keepdims=True)
        th = th * np.maximum(1 - step * mu / np.maximum(nr, 1e-12), 0.0)
        xn = th.T.ravel()
        tn = (1 + np.sqrt(1 + 4 * tk ** 2)) / 2
        z = xn + ((tk - 1) / tn) * (xn - x)
        x, tk = xn, tn
    th = x.reshape(We, Nc).T * s_scale
    return (th, adj) if return_adj else th


def physics_prior(kind, A, y, sigma, obs_tau, obs_uav, Phi, Nc, W, N, mu=0.3, s_scale=1e5,
                  sigma_b=0.05, b0_std=1.0, We=None):
    if kind == "none" or len(y) == 0:
        return np.zeros((Nc, W))
    if kind == "fista":
        return fista_prior(A, y, sigma, obs_tau, obs_uav, Phi, Nc, W, N, mu, s_scale, sigma_b, b0_std, We=We)
    if kind == "cvx":
        sol = solve_window(A, y, sigma, obs_tau, obs_uav, Phi, Nc, W, N, mu=mu, nu=0.1 * mu,
                           sigma_b=sigma_b, b0_std=b0_std, s_scale=s_scale)
        th = sol.theta
        return np.where(np.isfinite(th), th, 0.0)
    raise ValueError(kind)
