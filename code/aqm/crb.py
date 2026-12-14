"""Cramer-Rao and misspecified Cramer-Rao bounds for attribution (P4 groundwork).

Two building blocks:

1. `fim_gaussian(mean_fn, var_fn, theta)`: Fisher information of independent
   Gaussian readings y_n ~ N(mu_n(theta), v_n(theta)), including the information
   carried by a parameter-dependent variance (heteroscedastic noise of Eq. (6)):
       J_ij = sum_n d_i mu_n d_j mu_n / v_n + 0.5 * d_i v_n d_j v_n / v_n^2.
   Derivatives by central differences, so any forward model can be plugged in.

2. `mcrb_linear(A_assumed, A_true, s_true, Sigma)`: misspecified CRB for the
   strengths when the inversion operator differs from the truth (known source
   locations, linear model).  The pseudo-true parameter is the KL projection
       s0 = (A^T S^-1 A)^-1 A^T S^-1 A_true s_true,
   and the mean-squared-error bound is (A^T S^-1 A)^-1 + (s0 - s)(s0 - s)^T
   (Richmond & Horowitz, IEEE TSP 2015; Fortunati et al., IEEE SPM 2017).
"""
from __future__ import annotations

import numpy as np


def _jac(fn, theta, h):
    theta = np.asarray(theta, float)
    f0 = np.asarray(fn(theta), float)
    J = np.zeros((f0.size, theta.size))
    for i in range(theta.size):
        e = np.zeros_like(theta)
        e[i] = h[i]
        J[:, i] = (np.asarray(fn(theta + e)) - np.asarray(fn(theta - e))) / (2 * h[i])
    return f0, J


def fim_gaussian(mean_fn, var_fn, theta, h=None):
    theta = np.asarray(theta, float)
    if h is None:
        h = 1e-4 * np.maximum(np.abs(theta), 1.0)
    mu, Jm = _jac(mean_fn, theta, h)
    v, Jv = _jac(var_fn, theta, h)
    v = np.maximum(v, 1e-12)
    return (Jm / v[:, None]).T @ Jm + 0.5 * (Jv / v[:, None] ** 2).T @ Jv


def crb(J, ridge=0.0):
    J = J + ridge * np.eye(J.shape[0])
    return np.linalg.pinv(J)


def mcrb_linear(A_assumed, A_true, s_true, Sigma):
    Si = np.linalg.inv(Sigma)
    F = A_assumed.T @ Si @ A_assumed
    Finv = np.linalg.pinv(F)
    s0 = Finv @ A_assumed.T @ Si @ (A_true @ s_true)
    bias = s0 - s_true
    return Finv + np.outer(bias, bias), s0, Finv
