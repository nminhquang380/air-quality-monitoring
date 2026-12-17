"""Swarm environment (Sections III-IV): scenario bank truth, UAV kinematics, low-cost
sensing, cellular uplink, Kriging inputs and physics prior for the attribution model.

One decision step:
  1. each UAV moves to the waypoint chosen by its action, taking `reads_per_step`
     path-averaged readings on the way (Eq. (5)-(6)); readings enter its uplink buffer;
  2. stations report directly (wired);
  3. the uplink delivers part of each buffer (Eq. (13)-(14)); undelivered readings wait;
  4. `features()` builds the window input (Kriging field/variance per frame) and the
     physics prior from the readings delivered so far.
The reward (entropy reduction) is computed by the caller with the frozen attribution
model, see `aqm.marl`.
"""
from __future__ import annotations

import numpy as np

from .buildings import BuildingMap
from .channel import Uplink
from .config import Config
from .dispersion import PuffOperator
from .interp import lattice, ordinary_kriging
from .inversion import polynomial_background_basis
from .prior import physics_prior
from .sensing import LowCostSensor, SensorParams, noise_variance, path_points

ACTIONS = np.array([[0, 0, 0]] + [[np.cos(a), np.sin(a), 0] for a in np.arange(8) * np.pi / 4]
                   + [[0, 0, 1], [0, 0, -1]], float)
N_ACT = len(ACTIONS)


class SwarmEnv:
    def __init__(self, cfg: Config, bank, rng: np.random.Generator):
        self.cfg, self.bank, self.rng = cfg, bank, rng
        d, s = cfg.domain, cfg.sens
        self.levels = [d.z_station] + list(d.flight_levels)
        self.hmin, self.hmax = min(d.flight_levels), max(d.flight_levels)
        self.grid_pts = lattice(d.Lx, d.Ly, d.lattice_n, self.levels)
        self.cand = bank.cand
        self.Nc = len(self.cand)
        self.W = cfg.model.window
        self.T = cfg.scen.T
        self.delta = s.speed * cfg.scen.dt * 0.5      # horizontal displacement per step (m)
        self.sp = SensorParams(a0=s.a0, a_rh=s.a_rh, sigma0=s.sigma0, kappa=s.kappa, sigma_b=s.sigma_b,
                               b_init_std=s.b_init_std, gain_err_std=s.gain_err_std)
        self.stations = np.array([[x, y, d.z_station] for x, y in s.stations])
        ch = cfg.chan
        # one fixed district map (known to the edge and to every UAV)
        self.bmap = BuildingMap(d.Lx, d.Ly, ch.map_alpha, ch.map_beta, ch.map_gamma, seed=cfg.seed,
                                keepout=[(x, y, ch.bs_keepout) for x, y in ch.bs_xy])

    # ------------------------------------------------------------------ episode
    def reset(self, j=None, comm=True):
        c, s = self.cfg, self.cfg.sens
        self.j = int(self.rng.integers(len(self.bank))) if j is None else int(j)
        self.t = 0
        N = s.N
        self.pos = np.zeros((N, 3))
        for i in range(N):                       # start above roofs, away from peers
            while True:
                p = np.array([self.rng.uniform(200, c.domain.Lx - 200), self.rng.uniform(200, c.domain.Ly - 200),
                              self.rng.choice(c.domain.flight_levels)])
                if self.bmap.clear(p, c.chan.clearance)[0] and all(
                        np.linalg.norm(p - self.pos[j]) > c.marl.d_min + self.delta for j in range(i)):
                    self.pos[i] = p
                    break
        self.sensors = [LowCostSensor(self.sp, self.rng) for _ in range(N)]
        chan = c.chan if comm else type(c.chan)(**{**c.chan.__dict__, "enabled": False})
        self.uplink = Uplink(chan, N, self.rng, self.bmap)
        self.delivered = []          # list of reading dicts
        self._rid = 0
        # wind as measured by the edge (truth + error), used by the inversion operator
        sp_true, dr_true = self.bank.speed[self.j], self.bank.direc[self.j]
        self.wind_meas = (np.clip(sp_true + self.rng.normal(0, 0.3, len(sp_true)), 0.5, None),
                          dr_true + self.rng.normal(0, np.deg2rad(5.0), len(dr_true)))
        self.op = PuffOperator(self.cand, c.scen.dt, *self.wind_meas, stability=c.model.puff_stability,
                               zmix=c.domain.zmix, n_sub=3, sigma0=c.model.puff_sigma0,
                               sigma_scale=c.model.puff_sigma_scale)
        self.op_true = PuffOperator(self.cand, c.scen.dt, sp_true, dr_true, stability=c.model.puff_stability,
                                    zmix=c.domain.zmix, n_sub=3, sigma0=c.model.puff_sigma0,
                                    sigma_scale=c.model.puff_sigma_scale)
        self._rows = {}               # cache: (reading id, emission step, true?) -> (Nc,)
        self._krig = {}               # cache: (frame, number of delivered readings in it) -> (mean, var)
        self.alt_log = []
        return self

    # ------------------------------------------------------------------ dynamics
    def waypoints(self, i):
        p = self.pos[i]
        wp = p + ACTIONS * np.array([self.delta, self.delta, self.cfg.sens.dh])
        return wp

    def action_mask(self, i):
        d = self.cfg.domain
        wp = self.waypoints(i)
        ok = (wp[:, 0] >= 50) & (wp[:, 0] <= d.Lx - 50) & (wp[:, 1] >= 50) & (wp[:, 1] <= d.Ly - 50)
        ok &= (wp[:, 2] >= self.hmin - 1e-6) & (wp[:, 2] <= self.hmax + 1e-6)
        mid = 0.5 * (wp + self.pos[i])
        mid[:, 2] = wp[:, 2]
        ok &= self.bmap.clear(wp, self.cfg.chan.clearance) & self.bmap.clear(mid, self.cfg.chan.clearance)
        m = self.cfg.marl
        for j in range(len(self.pos)):
            if j == i:
                continue
            if np.linalg.norm(self.pos[j] - self.pos[i]) <= m.d_comm:
                ok &= np.linalg.norm(wp - self.pos[j], axis=1) >= m.d_min + self.delta    # Eq. (27)
        if not ok.any():
            ok[0] = True
        return ok

    def step(self, actions):
        c, s = self.cfg, self.cfg.sens
        k = self.t
        for i, a in enumerate(actions):
            p0 = self.pos[i].copy()
            p1 = self.waypoints(i)[a]
            self.sensors[i].step_drift()
            for r in range(s.reads_per_step):
                f0, f1 = r / s.reads_per_step, (r + 1) / s.reads_per_step   # sub-segment of the leg
                a_pt = p0 + f0 * (p1 - p0)
                b_pt = p0 + f1 * (p1 - p0)
                pts = path_points(a_pt, b_pt, 4)
                pts[:, 2] = p1[2]                      # level flight at the new altitude
                cbar = float(self.bank.sample_field(self.j, k, pts).mean())
                _, ycal = self.sensors[i].read(cbar, s.rh)
                self.uplink.enqueue(i, dict(id=self._rid, step=k, uav=i, pts=pts, y=ycal, ctrue=cbar))
                self._rid += 1
            self.pos[i] = p1
        for m, st in enumerate(self.stations):
            ctrue = float(self.bank.sample_field(self.j, k, st[None, :])[0])
            self.delivered.append(dict(id=self._rid, step=k, uav=-1, pts=st[None, :],
                                       y=ctrue + self.rng.normal(0, s.sigma_st), ctrue=ctrue))
            self._rid += 1
        got, los = self.uplink.transmit(self.pos, k, self.W)
        self.delivered += got
        self.alt_log.append(self.pos[:, 2].copy())
        self.t += 1
        return dict(delivered=len(got), los=los)

    @property
    def done(self):
        return self.t >= self.T

    # ------------------------------------------------------------------ inputs
    def _window(self, span=None):
        t_end = self.t - 1                         # last completed frame
        taus = list(range(t_end - (span or self.W) + 1, t_end + 1))
        return taus

    def _row(self, rd, tau_e, true=False):
        key = (rd["id"], tau_e, true)
        if key not in self._rows:
            if tau_e < 0 or tau_e > rd["step"]:
                v = np.zeros(self.Nc)
            else:
                op = self.op_true if true else self.op
                v = op.block(rd["pts"], (rd["step"] + 1) * self.cfg.scen.dt, tau_e).mean(axis=0)
            self._rows[key] = v
        return self._rows[key]

    def window_system(self, true_wind=False, span=None, lookback=0):
        """Stacked operator, readings and indices for the current window (delivered only);
        `span` > W extends it into the past (history for the physics prior); `lookback` adds that many
        emission frames before the first observation frame (columns only; readings are unchanged)."""
        taus = self._window(span)
        lo = taus[0]
        etaus = list(range(lo - lookback, lo)) + taus
        rds = [r for r in self.delivered if lo <= r["step"] <= taus[-1]]
        if not rds:
            return None
        A = np.array([np.concatenate([self._row(r, te, true_wind) for te in etaus]) for r in rds])
        y = np.array([r["y"] for r in rds])
        ctrue = np.array([r["ctrue"] for r in rds])
        sig = np.array([np.sqrt(noise_variance(max(r["y"], 0.0), self.sp)) if r["uav"] >= 0
                        else self.cfg.sens.sigma_st for r in rds])
        otau = np.array([r["step"] - lo for r in rds])
        ouav = np.array([r["uav"] for r in rds])
        Phi = np.array([polynomial_background_basis(r["pts"], self.cfg.domain.Lx, self.cfg.domain.Ly).mean(0)
                        for r in rds])
        return dict(A=A, y=y, sig=sig, otau=otau, ouav=ouav, Phi=Phi, ctrue=ctrue, taus=taus, lookback=lookback)

    def features(self, prior_kind=None):
        """Model input for the current step: Kriging field/variance per frame (W, L, n, n),
        mean wind of the window, physics prior (Nc, W)."""
        c = self.cfg
        n, L = c.domain.lattice_n, len(self.levels)
        taus = self._window()
        C = np.zeros((self.W, L, n, n), np.float32)
        V = np.zeros((self.W, L, n, n), np.float32)
        prior_mean = float(np.mean([r["y"] for r in self.delivered])) if self.delivered else 10.0
        for w, tau in enumerate(taus):
            rds = [r for r in self.delivered if r["step"] == tau]
            key = (tau, len(rds))
            if tau < 0 or not rds:
                m, v = ordinary_kriging(None, [], [], self.grid_pts, prior_mean=prior_mean)
            elif key in self._krig:                  # frame unchanged since last step (no late packets)
                m, v = self._krig[key]
            else:
                P = np.array([r["pts"].mean(0) for r in rds])
                y = np.array([r["y"] for r in rds])
                var = np.array([noise_variance(max(r["y"], 0), self.sp) if r["uav"] >= 0
                                else c.sens.sigma_st ** 2 for r in rds])
                m, v = ordinary_kriging(P, y, var, self.grid_pts)
                self._krig[key] = (m, v)
            C[w] = m.reshape(L, n, n)
            V[w] = v.reshape(L, n, n)
        k0 = max(self.t - 1, 0)
        ws, wd = self.wind_meas
        sl = slice(max(k0 - self.W + 1, 0), k0 + 1)
        u = np.array([np.mean(ws[sl] * np.cos(wd[sl])), np.mean(ws[sl] * np.sin(wd[sl]))], np.float32)
        # memory (H2): the prior is fitted over a history of `prior_span` x window frames, so the
        # group-sparse coupling across frames pools evidence from readings older than the model window;
        # only the columns of the last W frames are passed on
        H = self.W * max(int(c.model.prior_span), 1)
        kind = prior_kind or c.model.prior
        lb = int(c.model.prior_lookback) if kind == "fista" else 0
        sysw = self.window_system(span=H, lookback=lb)
        kind = prior_kind or c.model.prior
        adj_on = bool(c.model.adjoint) and kind == "fista"
        if sysw is None:
            prior = np.zeros((self.Nc, self.W))
            adj = np.zeros((self.Nc, self.W))
        else:
            args = (sysw["A"], sysw["y"], sysw["sig"], sysw["otau"], sysw["ouav"], sysw["Phi"], self.Nc, H, c.sens.N)
            kw = dict(mu=c.model.mu_prior, s_scale=c.model.s_scale, sigma_b=c.sens.sigma_b, b0_std=c.sens.b_init_std)
            if adj_on:
                from .prior import fista_prior
                prior, adj = fista_prior(*args, **kw, return_adj=True, We=H + lb)
                adj = np.arcsinh(adj / 3.0)[:, -self.W:]
            else:
                prior, adj = physics_prior(kind, *args, **kw, We=H + lb), np.zeros((self.Nc, self.W))
            prior = prior[:, -self.W:]
        if c.model.adjoint:      # extra columns [W:2W] carry the matched-filter feature; prior stays [:W]
            prior = np.concatenate([prior, adj], axis=1)
        return dict(C=C, V=V, wind=u, prior=prior.astype(np.float32))

    def targets(self):
        taus = self._window()
        R = np.zeros((self.Nc, self.W), np.float32)
        for w, tau in enumerate(taus):
            if tau >= 0:
                R[:, w] = self.bank.rates[self.j][:, tau]
        presence = np.zeros(self.Nc, np.float32)
        presence[self.bank.active[self.j]] = 1.0
        # observability of each candidate in this window (diagnostics only, not a model input): the largest
        # single-reading SNR of its predicted contribution, from the same (measured-wind) operator as the prior
        snr = np.zeros(self.Nc, np.float32)
        sysw = self.window_system()
        if sysw is not None:
            A = sysw["A"].reshape(len(sysw["y"]), self.W, self.Nc)
            contrib = np.einsum("rwk,kw->rk", A, R)
            snr = (np.abs(contrib) / sysw["sig"][:, None]).max(0).astype(np.float32)
        return dict(presence=presence, rates=R, snr=snr, t=np.int16(self.t))

    # ------------------------------------------------------------------ agent views
    def cand_grid_index(self, p):
        nc = self.cfg.domain.n_cand_side
        xs = np.unique(self.cand[:, 0])
        ys = np.unique(self.cand[:, 1])
        return int(np.argmin(np.abs(xs - p[0]))), int(np.argmin(np.abs(ys - p[1]))), nc

    def observations(self, u_cand, comm_aware=True):
        """Local observations (Eq. (28)) and the global state for the critic."""
        c, m = self.cfg, self.cfg.marl
        N, nc, v = c.sens.N, c.domain.n_cand_side, m.local_view
        U = u_cand.reshape(nc, nc)
        pad = v // 2
        Up = np.pad(U, pad)
        obs = []
        aoi = self.uplink.aoi(self.t) / max(self.T, 1)
        buf = self.uplink.buffer_len() / (c.sens.reads_per_step * self.W)
        for i in range(N):
            ix, iy, _ = self.cand_grid_index(self.pos[i])
            crop = Up[ix:ix + v, iy:iy + v].ravel()
            own = np.array([self.pos[i, 0] / c.domain.Lx, self.pos[i, 1] / c.domain.Ly,
                            (self.pos[i, 2] - self.hmin) / max(self.hmax - self.hmin, 1)])
            nb = np.zeros((N - 1, 3))
            q = 0
            for j in range(N):
                if j == i:
                    continue
                dvec = self.pos[j] - self.pos[i]
                if np.linalg.norm(dvec) <= m.d_comm:
                    nb[q] = dvec / np.array([c.domain.Lx, c.domain.Ly, max(self.hmax - self.hmin, 1)])
                q += 1
            if comm_aware and c.chan.enabled:
                capw = self.uplink.predicted_capacity(self.waypoints(i)) / c.sens.reads_per_step
                link = np.concatenate([[aoi[i], buf[i]], np.minimum(capw, 3.0)])
            else:
                link = np.zeros(2 + N_ACT)
            obs.append(np.concatenate([crop, own, nb.ravel(), link]).astype(np.float32))
        state = np.concatenate([u_cand, (self.pos / np.array([c.domain.Lx, c.domain.Ly, self.hmax])).ravel(),
                                aoi, buf]).astype(np.float32)
        return np.stack(obs), state

    @staticmethod
    def obs_dim(cfg):
        return cfg.marl.local_view ** 2 + 3 + 3 * (cfg.sens.N - 1) + 2 + N_ACT

    @staticmethod
    def state_dim(cfg):
        return cfg.domain.n_cand_side ** 2 + 3 * cfg.sens.N + 2 * cfg.sens.N
