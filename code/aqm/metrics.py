"""Evaluation metrics: OSPA (Schuhmacher et al., IEEE TSP 2008), detection, strength error."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def ospa(est, true, c=500.0, p=1.0):
    """OSPA distance between point sets est (m,d) and true (n,d) with cut-off c, order p."""
    est = np.atleast_2d(np.asarray(est, float)) if len(est) else np.zeros((0, 2))
    true = np.atleast_2d(np.asarray(true, float)) if len(true) else np.zeros((0, 2))
    m, n = len(est), len(true)
    if m == 0 and n == 0:
        return 0.0
    if m == 0 or n == 0:
        return float(c)
    if m > n:
        est, true, m, n = true, est, n, m
    D = np.minimum(np.linalg.norm(est[:, None, :] - true[None, :, :], axis=2), c) ** p
    r, col = linear_sum_assignment(D)
    return float(((D[r, col].sum() + (c ** p) * (n - m)) / n) ** (1.0 / p))


def precision_recall(est_idx, true_idx):
    est, tru = set(map(int, est_idx)), set(map(int, true_idx))
    tp = len(est & tru)
    prec = tp / len(est) if est else (1.0 if not tru else 0.0)
    rec = tp / len(tru) if tru else 1.0
    return prec, rec


def relative_strength_error(theta_hat, theta_true, rows):
    """Relative L2 error of the time-resolved profiles on the given rows."""
    rows = np.asarray(rows, int)
    if rows.size == 0:
        return float("nan")
    num = np.linalg.norm(theta_hat[rows] - theta_true[rows])
    den = np.linalg.norm(theta_true[rows])
    return float(num / max(den, 1e-12))
