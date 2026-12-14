"""Fast unit tests: python -m pytest -q tests"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from aqm.calibration import fit_collocation, synthetic_collocation
from aqm.crb import crb, fim_gaussian, mcrb_linear
from aqm.dispersion import PuffOperator, puff_concentration, steady_plume
from aqm.fv3d import FV3DSolver, Grid3D, Meteo, Source
from aqm.inversion import polynomial_background_basis, solve_window
from aqm.metrics import ospa


def test_puff_mass_conserved_with_reflection():
    xs = np.linspace(-600, 600, 121)
    zs = np.linspace(0, 400, 81)
    X, Y, Z = np.meshgrid(xs, xs, zs, indexing="ij")
    rec = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    c = puff_concentration(rec, np.array([0.0, 0.0, 5.0]), 0.0, 0.0, 300.0, "D", zmix=400.0)[:, 0]
    mass = c.sum() * (xs[1] - xs[0]) ** 2 * (zs[1] - zs[0])
    assert abs(mass - 1.0) < 0.05


def test_steady_plume_symmetry_and_upwind_zero():
    src = np.array([0.0, 0.0, 3.0])
    rec = np.array([[500, 40, 2], [500, -40, 2], [-500, 0, 2]])
    c = steady_plume(rec, src, 4.0, 0.0)
    assert np.isclose(c[0], c[1]) and c[2] == 0.0


def test_fv_no_source_no_inflow_stays_zero_and_source_mass_bounded():
    g = Grid3D(Lx=1000, Ly=1000, H=200, nx=20, ny=20, nz=10)
    s = FV3DSolver(grid=g)
    s.step(120, Meteo(), [], 0.0)
    assert s.c.max() == 0.0
    s.step(300, Meteo(), [Source(300, 500, 3, rate=lambda t: 1e5)], 0.0)
    mass = s.c.sum() * g.dx * g.dy * g.dz
    assert 0 < mass <= 1e5 * 300 * 1.001


def test_inversion_recovers_support_inverse_crime():
    rng = np.random.default_rng(0)
    xs = np.linspace(250, 1750, 5)
    cand = np.array([(x, y, 3.0) for x in xs for y in xs])
    W, dt = 6, 60.0
    op = PuffOperator(cand, dt, np.full(W, 4.0), np.full(W, np.deg2rad(20)))
    th = np.zeros((len(cand), W))
    th[[6, 18]] = 5e5
    A, otau, ouav, Phi = [], [], [], []
    for step in range(W):
        for i in range(3):
            for _ in range(8):
                p = np.array([[rng.uniform(0, 2000), rng.uniform(0, 2000), 20.0]])
                A.append(np.hstack([op.block(p, (step + 1) * dt, tau) for tau in range(W)])[0])
                otau.append(step)
                ouav.append(i)
                Phi.append(polynomial_background_basis(p, 2000, 2000)[0])
    A, Phi = np.array(A), np.array(Phi)
    y = A @ th.flatten(order="F") + 8.0 + rng.normal(0, 0.5, len(A))
    sol = solve_window(A, y, np.full(len(y), 0.5), otau, ouav, Phi, len(cand), W, 3,
                       mu=0.3, nu=0.1, s_scale=1e5, refit_frac=0.3)
    top = set(np.argsort(-sol.theta.mean(1))[:2])
    assert top == {6, 18}


def test_calibration_recovers_gain():
    df = synthetic_collocation(n_sensors=3, n_per=1500)
    res = fit_collocation(df, "ref", "raw", "rh", "sensor", "t")
    a0, arh, _ = res["multiplicative_a0_arh_offset"]
    assert abs(a0 - 1.4) < 0.1 and abs(arh - 0.6) < 0.2


def test_ospa():
    assert ospa([[0, 0]], [[0, 0]]) == 0.0
    assert np.isclose(ospa([], [[0, 0]], c=100), 100)
    assert np.isclose(ospa([[0, 0]], [[0, 0], [5000, 0]], c=100), 50)


def test_crb_scales_with_noise_and_mcrb_zero_bias_when_matched():
    rec = np.column_stack([np.full(15, 600.0), np.linspace(-300, 300, 15), np.full(15, 20.0)])

    def mean(th):
        return th[2] * steady_plume(rec, np.array([th[0], th[1], 3.0]), 4.0, 0.0)
    th = np.array([0.0, 0.0, 5e5])
    J1 = fim_gaussian(mean, lambda t: np.full(15, 1.0), th, h=np.array([1, 1, 500.0]))
    J4 = fim_gaussian(mean, lambda t: np.full(15, 4.0), th, h=np.array([1, 1, 500.0]))
    assert np.allclose(crb(J4), 4 * crb(J1), rtol=1e-3)
    A = np.abs(np.random.default_rng(1).normal(size=(20, 3)))
    M, s0, Finv = mcrb_linear(A, A, np.ones(3), np.eye(20))
    assert np.allclose(s0, 1.0) and np.allclose(M, Finv)


# ---------------------------------------------------------------- pipeline components
def test_building_los_and_buffer_drops_old():
    from aqm.buildings import BuildingMap
    from aqm.channel import Uplink
    from aqm.config import ChannelCfg
    bm = BuildingMap(1000, 1000, seed=0)
    bm.heights[:] = 20.0
    x0 = bm.off + bm.side / 2                     # centre of the first footprint
    p = np.array([[x0, x0 + 3 * bm.pitch, 10.0]])
    q = np.array([[x0, x0, 10.0]])                # same row of buildings, below the roofs
    assert not bm.los(p, q)[0]
    p[0, 2] = q[0, 2] = 60.0                      # both above the roofs
    assert bm.los(p, q)[0]
    u = Uplink(ChannelCfg(), 1, np.random.default_rng(0), bm)
    for k in range(10):
        u.enqueue(0, dict(step=k))
    u.cfg.D_bits = 1e12                           # nothing fits: only window dropping acts
    u.transmit(np.array([[500.0, 500.0, 60.0]]), step=9, window=3)
    assert all(r["step"] > 6 for r in u.buf[0])


def test_fista_prior_matches_cvx_on_small_problem():
    from aqm.prior import physics_prior
    rng = np.random.default_rng(3)
    Nc, W, N = 6, 3, 2
    A = np.abs(rng.normal(size=(30, Nc * W))) * 1e-5
    th = np.zeros((Nc, W))
    th[2] = 3e5
    otau = np.repeat(np.arange(W), 10)
    ouav = np.tile(np.r_[0, 1, -1, -1, -1, -1, -1, -1, -1, -1], W)
    Phi = np.ones((30, 1))
    y = A @ th.flatten(order="F") + 5.0 + rng.normal(0, 0.1, 30)
    a = physics_prior("fista", A, y, np.full(30, 0.1), otau, ouav, Phi, Nc, W, N, mu=0.1)
    b = physics_prior("cvx", A, y, np.full(30, 0.1), otau, ouav, Phi, Nc, W, N, mu=0.1)
    assert np.argmax(a.mean(1)) == np.argmax(b.mean(1)) == 2


def test_model_forward_shapes_and_env_step(tmp_path):
    import torch
    from aqm.config import apply_overrides, preset
    from aqm.env import SwarmEnv
    from aqm.model import AttributionNet
    from aqm.scenario import Bank, build_bank
    cfg = apply_overrides(preset("quick"), [f"out_dir={tmp_path}"])
    build_bank(cfg, [1, 2], str(tmp_path / "b.npz"), verbose=False)
    bank = Bank(str(tmp_path / "b.npz"), cfg)
    env = SwarmEnv(cfg, bank, np.random.default_rng(0)).reset(j=0)
    for _ in range(3):
        env.step([int(np.flatnonzero(env.action_mask(i))[0]) for i in range(cfg.sens.N)])
    f = env.features()
    net = AttributionNet(cfg, bank.cand)
    t = lambda a: torch.as_tensor(a)[None]
    lg, s = net(t(f["C"]), t(f["V"]), t(f["wind"]), t(f["prior"]))
    assert lg.shape == (1, len(bank.cand)) and s.shape == (1, len(bank.cand), cfg.model.window)
    o, st = env.observations(np.zeros(len(bank.cand)))
    assert o.shape == (cfg.sens.N, SwarmEnv.obs_dim(cfg)) and st.shape == (SwarmEnv.state_dim(cfg),)
