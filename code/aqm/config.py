"""Experiment configuration. Two presets:

  quick : runs end-to-end on a laptop / 2-core sandbox in ~10-20 min (tiny sizes; a
          smoke test of the whole pipeline, NOT paper results)
  full  : paper-scale settings for the La Trobe server (many cores, GPUs)

Every field can be overridden from the command line of the scripts with
--set key=value (dotted keys for nested dataclasses, e.g. --set channel.D_bits=2e5).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass


@dataclass
class DomainCfg:
    Lx: float = 2000.0
    Ly: float = 2000.0
    zmix: float = 300.0
    nx: int = 20                  # FV grid (truth)
    nz_fv: int = 10
    flight_levels: tuple = (30.0, 60.0, 90.0)    # receptor levels h_1..h_Nz (m); ground level z_st added
    z_station: float = 3.0
    n_cand_side: int = 6          # candidate lattice n x n (|C| = n^2)
    cand_margin: float = 250.0
    cand_height: float = 3.0      # height of ground-level emitters (m)
    stack_frac: float = 0.5       # fraction of candidate sites that are elevated stacks (inventory-known)
    stack_h_min: float = 15.0     # stack height range (m)
    stack_h_max: float = 60.0
    lattice_n: int = 20           # receptor lattice per level (n x n) used by interpolation / network


@dataclass
class ScenarioCfg:
    K_min: int = 1
    K_max: int = 3
    rate_min: float = 1e6         # ug/s (1-5 g/s: industrial point sources)
    rate_max: float = 5e6
    diurnal_amp: float = 0.3
    wind_mean_min: float = 2.5
    wind_mean_max: float = 6.0
    wind_dir_rw_deg: float = 3.0  # direction random walk per step
    bg_min: float = 5.0
    bg_max: float = 12.0
    dt: float = 60.0              # decision interval Delta_tau (s)
    T: int = 15                   # mission steps
    spinup: int = 6
    v_d: float = 0.002
    u_star: float = 0.4
    Kh: float = 15.0


@dataclass
class SensingCfg:
    N: int = 4                    # UAVs
    speed: float = 5.0            # m/s
    reads_per_step: int = 3
    Ta: float = 10.0
    stations: tuple = ((400.0, 400.0), (1600.0, 1000.0), (900.0, 1650.0))
    sigma_st: float = 1.0
    a0: float = 1.4
    a_rh: float = 0.5
    sigma0: float = 2.0
    kappa: float = 0.10
    sigma_b: float = 0.05
    b_init_std: float = 1.0
    gain_err_std: float = 0.05
    rh: float = 60.0
    dh: float = 30.0              # altitude change per vertical action


@dataclass
class ChannelCfg:
    enabled: bool = True
    bs_xy: tuple = ((500.0, 500.0), (1500.0, 500.0), (1000.0, 1500.0))
    h_bs: float = 25.0
    # synthetic 2.5D city (ITU-R P.1410 parameters; urban): built-up ratio, buildings/km^2, Rayleigh height scale
    map_alpha: float = 0.3
    map_beta: float = 500.0
    map_gamma: float = 15.0
    bs_keepout: float = 30.0      # open space (m) around each BS site
    clearance: float = 5.0        # minimum height above roofs for a waypoint
    # excess losses of Al-Hourani et al., IEEE WCL 2014 (urban); shadowing spreads (dB)
    eta_los_db: float = 1.0
    eta_nlos_db: float = 20.0
    shadow_los_db: float = 2.0
    shadow_nlos_db: float = 6.0
    fc_hz: float = 2.0e9
    P_u_dbm: float = 23.0         # UE maximum transmit power
    noise_dbm: float = -110.0     # thermal noise over B_u with noise figure, plus ground-UE interference rise
    B_u_hz: float = 180e3         # one LTE resource block
    D_bits: float = 5.0e5         # packet per reading: time stamp, pose, raw particle-size histogram frames
    tx_time: float = 1.0          # uplink air time per decision step (s)


@dataclass
class ModelCfg:
    patch: int = 5                # patch side (lattice cells)
    d: int = 64
    layers: int = 2
    heads: int = 4
    dropout: float = 0.3
    mc_passes: int = 4            # B
    window: int = 6               # L_w + 1 frames
    prior: str = "fista"          # fista | cvx | none
    mu_prior: float = 0.3
    prior_lookback: int = 8       # extra emission frames before the prior's history (plumes in transit); fista only
    prior_span: int = 2           # physics prior fitted over prior_span x window frames (memory)
    adjoint: bool = True          # extra per-candidate matched-filter (adjoint back-projection) feature
    token_drop: float = 0.0      # train-time (and MC) random dropping of whole lattice tokens
    # inversion-operator calibration against FV fields of TRAINING scenarios (corr 0.79 -> 0.87, see experiments.md iter 13)
    puff_stability: str = "E"
    puff_sigma_scale: float = 1.3  # scale of the Briggs sigmas
    puff_sigma0: float = 30.0      # initial source size (m); the 50 m FV cell smears a point source
    cand_self_attn: bool = True   # self-attention among candidate queries after the cross-attention
    s_scale: float = 5e5          # strength unit, matched to the 5x larger emission rates
    epochs: int = 15
    patience: int = 5                # early stopping on validation loss
    weight_decay: float = 0.05
    lr: float = 3e-4
    batch: int = 16
    alpha_str: float = 0.05          # strength MAE is in s_scale units; keep it from swamping the focal term
    focal_alpha: float = 0.9         # weight of the (rare) positive class in the focal loss
    alpha_sparse: float = 1e-3
    alpha_tv: float = 1e-3
    det_thresh: float = 0.5


@dataclass
class MarlCfg:
    episodes: int = 60
    episodes_per_update: int = 4
    ppo_epochs: int = 4
    clip: float = 0.2
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    gamma: float = 1.0
    gae_lambda: float = 0.95
    entropy_coef: float = 0.01
    hidden: int = 128
    local_view: int = 5           # local crop of the candidate-lattice uncertainty map
    d_min: float = 50.0
    d_comm: float = 800.0
    comm_aware: bool = True       # False -> train with ideal delivery and no link features


@dataclass
class Config:
    name: str = "quick"
    seed: int = 0
    out_dir: str = "results/quick"
    n_train_scen: int = 24
    n_val_scen: int = 4
    n_test_scen: int = 6
    traj_per_scen: int = 4
    workers: int = 2
    device: str = "cpu"
    domain: DomainCfg = field(default_factory=DomainCfg)
    scen: ScenarioCfg = field(default_factory=ScenarioCfg)
    sens: SensingCfg = field(default_factory=SensingCfg)
    chan: ChannelCfg = field(default_factory=ChannelCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    marl: MarlCfg = field(default_factory=MarlCfg)


def preset(name: str) -> Config:
    c = Config()
    if name == "quick":
        return c
    if name == "full":
        c.name, c.out_dir = "full", "results/full"
        c.n_train_scen, c.n_val_scen, c.n_test_scen, c.traj_per_scen = 2000, 200, 100, 4
        c.workers, c.device = 48, "cuda"
        c.domain = DomainCfg(nx=40, nz_fv=20, flight_levels=(30.0, 50.0, 70.0, 90.0, 110.0),
                             n_cand_side=8, lattice_n=40)
        c.scen = ScenarioCfg(K_max=5, T=30, spinup=10)
        c.sens = SensingCfg(N=6)
        c.model = ModelCfg(patch=5, d=128, layers=4, heads=8, mc_passes=10, window=10,
                           prior="fista", epochs=60, batch=64)
        c.marl = MarlCfg(episodes=3000, episodes_per_update=48, ppo_epochs=8, hidden=256)
        return c
    if name == "dev":
        # mid-scale preset for fast iteration (agent loop): same physics/geometry as full, ~1/5 of the data
        c = preset("full")
        c.name, c.out_dir = "dev", "results/dev"
        c.n_train_scen, c.n_val_scen, c.n_test_scen = 1000, 60, 40
        c.model.epochs = 40
        c.marl.episodes = 480
        return c
    raise ValueError(name)


def apply_overrides(cfg: Config, sets: list[str] | None) -> Config:
    for s in sets or []:
        key, val = s.split("=", 1)
        obj = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            obj = getattr(obj, p)
        cur = getattr(obj, parts[-1])
        if isinstance(cur, bool):
            v = val.lower() in ("1", "true", "yes")
        elif isinstance(cur, (int, float, str)):
            v = type(cur)(float(val)) if isinstance(cur, int) and not isinstance(cur, bool) else type(cur)(val)
        else:
            v = json.loads(val)
            v = tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v
        setattr(obj, parts[-1], v)
    return cfg


def to_dict(cfg) -> dict:
    return asdict(cfg) if is_dataclass(cfg) else dict(cfg)


def from_dict(d: dict) -> Config:
    c = Config()
    for f in fields(Config):
        if f.name not in d:
            continue
        v = d[f.name]
        if is_dataclass(getattr(c, f.name)):
            sub = getattr(c, f.name)
            for k, x in v.items():
                if not hasattr(sub, k):          # field removed since the config was saved
                    continue
                cur = getattr(sub, k)
                setattr(sub, k, tuple(tuple(y) if isinstance(y, list) else y for y in x) if isinstance(cur, tuple) else x)
        else:
            setattr(c, f.name, v)
    return c
