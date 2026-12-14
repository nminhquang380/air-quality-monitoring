"""Physics-prior convex inversion, Eq. (19) of the paper (convex relaxation of P1).

min_{Theta>=0, B, O}  sum_obs ((y - yhat)/sigma)^2
                      + mu * sum_k ||Theta_k,:||_2            (group sparsity, row support)
                      + nu * sum_tau ||s_tau - s_{tau-1}||_1   (temporal smoothness)
                      + (1/sigma_b^2) sum_tau ||b_tau - b_{tau-1}||^2   (offset random walk)

yhat_obs = A[obs] vec(Theta) + Phi[obs] beta_{tau(obs)} + b_{uav(obs), tau(obs)}

A is built by `aqm.dispersion.PuffOperator.window_matrix` with tau-major column
order, i.e. column w*Nc + k is candidate k emitting during window step w.
"""
from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np


@dataclass
class WindowSolution:
    theta: np.ndarray        # (Nc, W) emission rates (ug/s)
    beta: np.ndarray         # (Nb, W)
    bias: np.ndarray         # (N, W)
    status: str
    objective: float

    def active(self, s_th: float):
        """Active set of Eq. (10): windowed-mean emission above threshold."""
        return np.where(self.theta.mean(axis=1) >= s_th)[0]


def solve_window(A, y, sigma, obs_tau, obs_uav, Phi, Nc, W, N, refit_frac=None,
                 mu=1.0, nu=0.1, sigma_b=0.05, b_prev=None, b0_std=1.0, s_scale=1e3,
                 use_bias=True, use_background=True, solver=None, verbose=False) -> WindowSolution:
    A = np.asarray(A, float)
    y = np.asarray(y, float)
    sigma = np.asarray(sigma, float)
    n = len(y)
    obs_tau = np.asarray(obs_tau, int)
    obs_uav = np.asarray(obs_uav, int)

    Th = cp.Variable((Nc, W), nonneg=True)                  # scaled emission (units of s_scale)
    pred = (A * s_scale) @ cp.vec(Th, order="F")
    S = np.zeros((W, n))
    S[obs_tau, np.arange(n)] = 1.0
    reg = 0
    if use_background:
        Nb = Phi.shape[1]
        Be = cp.Variable((Nb, W))
        pred = pred + cp.sum(cp.multiply(np.asarray(Phi, float).T, Be @ S), axis=0)
    if use_bias:
        Bi = cp.Variable((N, W))
        U = np.zeros((N, n))
        mob = obs_uav >= 0
        U[obs_uav[mob], np.arange(n)[mob]] = 1.0
        pred = pred + cp.sum(cp.multiply(U, Bi @ S), axis=0)
        # offset random walk; the first column is anchored either to the previous
        # window's estimate (sigma_b) or, at mission start, to the prior spread b0_std
        if b_prev is None:
            reg = reg + cp.sum_squares(Bi[:, 0]) / b0_std ** 2
        else:
            reg = reg + cp.sum_squares(Bi[:, 0] - np.asarray(b_prev, float)) / sigma_b ** 2
        if W > 1:
            reg = reg + cp.sum_squares(Bi[:, 1:] - Bi[:, :-1]) / sigma_b ** 2
    misfit = cp.sum_squares(cp.multiply(1.0 / sigma, y - pred))
    group = cp.sum(cp.norm(Th, 2, axis=1))
    tv = cp.sum(cp.abs(Th[:, 1:] - Th[:, :-1])) if W > 1 else 0
    prob = cp.Problem(cp.Minimize(misfit + mu * group + nu * tv + reg))
    prob.solve(solver=solver or cp.CLARABEL, verbose=verbose)
    theta = np.asarray(Th.value) * s_scale if Th.value is not None else np.full((Nc, W), np.nan)
    beta = np.asarray(Be.value) if use_background and Be.value is not None else np.zeros((0, W))
    bias = np.asarray(Bi.value) if use_bias and Bi.value is not None else np.zeros((N, W))
    sol = WindowSolution(theta, beta, bias, prob.status, float(prob.value) if prob.value is not None else np.nan)
    if refit_frac is not None and np.all(np.isfinite(theta)) and theta.max() > 0:
        # locate-then-quantify: re-estimate strengths on the selected support without
        # the group penalty, which removes the shrinkage bias of the l2,1 norm
        rm = theta.mean(axis=1)
        sup = np.where(rm >= refit_frac * rm.max())[0]
        cols = np.concatenate([w * Nc + sup for w in range(W)])
        sub = solve_window(A[:, cols], y, sigma, obs_tau, obs_uav, Phi, len(sup), W, N,
                           mu=0.0, nu=nu, sigma_b=sigma_b, b_prev=b_prev, b0_std=b0_std,
                           s_scale=s_scale, use_bias=use_bias, use_background=use_background,
                           solver=solver, refit_frac=None)
        th = np.zeros((Nc, W))
        th[sup] = sub.theta
        sol = WindowSolution(th, sub.beta, sub.bias, sub.status, sub.objective)
    return sol


def polynomial_background_basis(points, Lx, Ly, order=1):
    """Low-order smooth basis Phi evaluated at points (P, 3): 1, x, y (and xy, x^2, y^2 for order 2)."""
    x = points[:, 0] / Lx - 0.5
    y = points[:, 1] / Ly - 0.5
    cols = [np.ones_like(x), x, y]
    if order >= 2:
        cols += [x * y, x ** 2, y ** 2]
    return np.column_stack(cols)
