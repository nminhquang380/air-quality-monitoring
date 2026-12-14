"""Measurement model of Section III-B (Eqs. (5)-(7)).

raw_i(t) = a_i(RH_t) * mean_{s in [t-T_a, t]} c(p_i(s), s) + b_i(t) + n_i(t)
y_i(t)   = raw_i(t) / a_hat_i(RH_t)          (pre-deployment calibration)
b_i(t)   = b_i(t-1) + w_i(t),  w ~ N(0, sigma_b^2)            (offset drift)
n_i(t)   ~ N(0, sigma_0^2 + kappa^2 * cbar^2)                  (heteroscedastic)

Optional rotor-wash artefact: readings taken while descending are scaled by
(1 + descent_bias) (Hedworth et al., Drones 2022).  The paper's protocol samples
in level flight / hover, so this is only used for robustness tests.

Every parameter default is a placeholder: run `experiments/fit_lowcost.py` on
co-location data and pass the fitted values.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SensorParams:
    a0: float = 1.4             # dry gain (raw / reference); placeholder
    a_rh: float = 0.5           # humidity sensitivity of the gain, gain = a0*(1 + a_rh*(RH/100)^2)
    sigma0: float = 2.0         # noise floor (ug/m^3, after calibration)
    kappa: float = 0.10         # relative noise coefficient
    sigma_b: float = 0.05       # offset random-walk std per decision step (ug/m^3)
    b_init_std: float = 1.0     # initial offset spread across sensors
    gain_err_std: float = 0.05  # residual error of the calibrated gain a_hat / a - 1
    descent_bias: float = 0.0   # e.g. 0.5 reproduces the CFD descent artefact


def gain(rh, a0, a_rh):
    rh = np.clip(np.asarray(rh, float), 0.0, 99.0) / 100.0
    return a0 * (1.0 + a_rh * rh ** 2)


class LowCostSensor:
    def __init__(self, params: SensorParams, rng: np.random.Generator):
        self.p = params
        self.rng = rng
        self.b = rng.normal(0.0, params.b_init_std)
        # calibration is imperfect: a_hat = a * (1 + eps)
        self.cal_err = rng.normal(0.0, params.gain_err_std)

    def step_drift(self):
        self.b += self.rng.normal(0.0, self.p.sigma_b)

    def read(self, cbar: float, rh: float, descending: bool = False):
        """Return (raw, calibrated) reading for a path-averaged true value cbar."""
        p = self.p
        a = gain(rh, p.a0, p.a_rh)
        true_seen = cbar * (1.0 + p.descent_bias if descending else 1.0)
        noise = self.rng.normal(0.0, np.sqrt(p.sigma0 ** 2 + (p.kappa * cbar) ** 2))
        # offset and noise are expressed in calibrated units; multiply by a for raw
        raw = a * (true_seen + self.b + noise)
        a_hat = a * (1.0 + self.cal_err)
        return raw, raw / a_hat


def path_points(p0, p1, n=5):
    """Equally spaced points along a straight level-flight segment (inclusive of ends)."""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    w = (np.arange(n) + 0.5) / n
    return p0[None, :] + w[:, None] * (p1 - p0)[None, :]


def noise_variance(pred, params: SensorParams):
    """Mobile variance of Eq. (6) evaluated at a predicted (e.g. interpolated) value."""
    return params.sigma0 ** 2 + (params.kappa * np.maximum(pred, 0.0)) ** 2
