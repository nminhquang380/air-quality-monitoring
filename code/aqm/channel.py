"""Cellular uplink of Section III-C with map-based (deterministic) line of sight.

The edge and every UAV know the 2.5D building map and the BS sites, so the LoS state
of each UAV-BS link is computed by ray casting (`BuildingMap.los`) instead of drawn
from an elevation-angle probability.  Path loss: free space + state-dependent excess
loss (eta values of Al-Hourani et al., IEEE WCL 2014, urban).  A log-normal
shadowing term with state-dependent spread captures what the 2.5D map misses
(vegetation, vehicles, small structures).  Each UAV is served by the BS with the
largest map-predicted SNR, on its own resource block.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .buildings import BuildingMap
from .config import ChannelCfg

C0 = 299_792_458.0


class Uplink:
    def __init__(self, cfg: ChannelCfg, N: int, rng: np.random.Generator, bmap: BuildingMap | None = None):
        self.cfg = cfg
        self.N = N
        self.rng = rng
        self.bs = np.column_stack([np.asarray(cfg.bs_xy, float), np.full(len(cfg.bs_xy), cfg.h_bs)])
        self.map = bmap
        self.buf = [deque() for _ in range(N)]
        self.last_delivered = np.full(N, -1)
        self.stats = dict(sent=0, delivered=0, dropped=0)

    # ---------- channel ----------
    def link_state(self, p):
        """LoS indicators (P, M) and 3D distances (P, M) to every BS."""
        p = np.atleast_2d(p)
        P, M = len(p), len(self.bs)
        a = np.repeat(p, M, axis=0)
        b = np.tile(self.bs, (P, 1))
        los = np.ones(P * M, bool) if self.map is None else self.map.los(a, b)
        d = np.linalg.norm(a - b, axis=1)
        return los.reshape(P, M), d.reshape(P, M)

    def pathloss_db(self, d, los):
        fspl = 20 * np.log10(4 * np.pi * self.cfg.fc_hz * d / C0)
        return fspl + np.where(los, self.cfg.eta_los_db, self.cfg.eta_nlos_db)

    def predicted(self, p):
        """Map-predicted serving BS, LoS state and SNR (dB) without shadowing."""
        los, d = self.link_state(p)
        snr = self.cfg.P_u_dbm - self.pathloss_db(d, los) - self.cfg.noise_dbm
        m = np.argmax(snr, axis=1)
        idx = np.arange(len(m))
        return m, los[idx, m], snr[idx, m]

    def capacity(self, snr_db):
        R = self.cfg.B_u_hz * np.log2(1 + 10 ** (np.asarray(snr_db) / 10))
        return np.floor(R * self.cfg.tx_time / self.cfg.D_bits).astype(int)

    def predicted_capacity(self, pts):
        """Packets per step the map predicts at candidate positions (P,3): an observation feature."""
        return self.capacity(self.predicted(pts)[2])

    # ---------- buffering ----------
    def enqueue(self, i, reading):
        self.buf[i].append(reading)
        self.stats["sent"] += 1

    def transmit(self, positions, step, window):
        """One decision step of uplink; returns delivered readings and the LoS states."""
        delivered = []
        if not self.cfg.enabled:
            for i in range(self.N):
                while self.buf[i]:
                    r = self.buf[i].popleft()
                    delivered.append(r)
                    self.last_delivered[i] = max(self.last_delivered[i], r["step"])
                    self.stats["delivered"] += 1
            return delivered, np.ones(self.N, bool)
        _, los, snr = self.predicted(positions)
        sh = np.where(los, self.cfg.shadow_los_db, self.cfg.shadow_nlos_db)
        cap = self.capacity(snr + self.rng.normal(0.0, 1.0, self.N) * sh)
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
