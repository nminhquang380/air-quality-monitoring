"""Cellular uplink of Section III-C: probabilistic LoS air-to-ground channel
(Al-Hourani et al., IEEE WCL 2014), FIFO packet buffer, age of information.

The LoS probability depends only on the UAV/BS geometry through the elevation
angle, i.e. the building layout enters statistically via (a, b); no building map
or per-link blockage knowledge is required by the UAV or the planner.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .config import ChannelCfg

C0 = 299_792_458.0


class Uplink:
    def __init__(self, cfg: ChannelCfg, N: int, rng: np.random.Generator):
        self.cfg = cfg
        self.N = N
        self.rng = rng
        self.bs = np.asarray(cfg.bs_xy, float)
        self.buf = [deque() for _ in range(N)]
        self.last_delivered = np.full(N, -1)       # acquisition step of newest delivered reading
        self.stats = dict(sent=0, delivered=0, dropped=0)

    # ---------- channel ----------
    def _geom(self, p):
        p = np.atleast_2d(p)
        r = np.linalg.norm(p[:, None, :2] - self.bs[None, :, :], axis=2)
        dz = p[:, None, 2] - self.cfg.h_bs
        d = np.sqrt(r ** 2 + dz ** 2)
        theta = np.degrees(np.arctan2(dz, np.maximum(r, 1e-3)))
        return r, d, theta

    def p_los(self, theta):
        a, b = self.cfg.a, self.cfg.b
        return 1.0 / (1.0 + a * np.exp(-b * (theta - a)))

    def pathloss_db(self, d, los):
        fspl = 20 * np.log10(4 * np.pi * self.cfg.fc_hz * d / C0)
        return fspl + np.where(los, self.cfg.eta_los_db, self.cfg.eta_nlos_db)

    def serving(self, p):
        """Serving BS (min expected path loss), its LoS probability and distance."""
        r, d, th = self._geom(p)
        pl = self.p_los(th)
        exp_pl = pl * self.pathloss_db(d, True) + (1 - pl) * self.pathloss_db(d, False)
        m = np.argmin(exp_pl, axis=1)
        idx = np.arange(len(m))
        return m, pl[idx, m], d[idx, m]

    def rate(self, p, los):
        _, _, d = self.serving(p)
        L = self.pathloss_db(d, los)
        snr_db = self.cfg.P_u_dbm - L - self.cfg.noise_dbm
        return self.cfg.B_u_hz * np.log2(1 + 10 ** (snr_db / 10))

    def los_prob_at(self, pts):
        """LoS probability toward the serving BS for arbitrary candidate positions (P,3)."""
        return self.serving(pts)[1]

    # ---------- buffering ----------
    def enqueue(self, i, reading):
        self.buf[i].append(reading)
        self.stats["sent"] += 1

    def transmit(self, positions, step, window):
        """One decision step of uplink. Returns list of delivered readings and the
        realised LoS states. Readings older than the window are dropped."""
        delivered = []
        if not self.cfg.enabled:
            for i in range(self.N):
                while self.buf[i]:
                    r = self.buf[i].popleft()
                    delivered.append(r)
                    self.last_delivered[i] = max(self.last_delivered[i], r["step"])
                    self.stats["delivered"] += 1
            return delivered, np.ones(self.N, bool)
        _, pl, _ = self.serving(positions)
        los = self.rng.random(self.N) < pl
        R = self.rate(positions, los)
        cap = np.floor(R * self.cfg.tx_time / self.cfg.D_bits).astype(int)
        for i in range(self.N):
            while self.buf[i] and self.buf[i][0]["step"] <= step - window:
                self.buf[i].popleft()
                self.stats["dropped"] += 1
            for _ in range(cap[i]):
                if not self.buf[i]:
                    break
                r = self.buf[i].popleft()
                delivered.append(r)
                self.last_delivered[i] = max(self.last_delivered[i], r["step"])
                self.stats["delivered"] += 1
        return delivered, los

    def aoi(self, step):
        return np.where(self.last_delivered >= 0, step - self.last_delivered, step + 1)

    def buffer_len(self):
        return np.array([len(b) for b in self.buf])
