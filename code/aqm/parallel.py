"""Process pool for MARL rollouts and evaluation.

Each worker holds its own environment, scenario bank and a copy of the frozen
attribution model on one GPU (workers are spread round-robin over the visible GPUs)
or on CPU.  The environment (Kriging, physics prior, uplink) is CPU work, so the
speed-up comes from running many episodes at once; the model forward passes, which
dominate on CPU, become cheap on GPU.  Workers are started with `spawn` so CUDA is
initialised safely in each of them.
"""
from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

_G = {}


def _init(cfg_dict, bank_path, model_path, ngpu, seed):
    from .config import from_dict
    from .env import SwarmEnv
    from .marl import Attributor
    from .model import AttributionNet
    from .scenario import Bank
    torch.set_num_threads(1)
    ident = mp.current_process()._identity
    wid = (ident[0] - 1) if ident else 0
    dev = f"cuda:{wid % ngpu}" if ngpu > 0 else "cpu"
    cfg = from_dict(cfg_dict)
    bank = Bank(bank_path, cfg)
    net = AttributionNet(cfg, bank.cand)
    net.load_state_dict(torch.load(model_path, map_location="cpu"))
    _G.update(cfg=cfg, bank=bank, attr=Attributor(net, cfg, dev), wid=wid,
              env=SwarmEnv(cfg, bank, np.random.default_rng(seed + 7919 * wid)))


def rollout_task(args):
    from .marl import Actor, rollout
    from .env import SwarmEnv
    actor_state, comm_aware, channel, greedy, j, seed = args
    cfg, env = _G["cfg"], _G["env"]
    env.rng = np.random.default_rng(seed)
    actor = Actor(SwarmEnv.obs_dim(cfg), cfg.marl.hidden)
    actor.load_state_dict(actor_state)
    buf = rollout(env, _G["attr"], actor, None, cfg, comm_aware=comm_aware, greedy=greedy, j=j, channel=channel)
    return {k: np.asarray(v) for k, v in buf.items()}


def eval_task(args):
    from .pipeline import evaluate_one
    return evaluate_one(_G["cfg"], _G["bank"], _G["attr"], *args)


def make_pool(cfg, bank_path, model_path, workers=None):
    ngpu = torch.cuda.device_count() if str(cfg.device).startswith("cuda") else 0
    from .config import to_dict
    n = workers or cfg.workers
    return ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=_init,
                               initargs=(to_dict(cfg), bank_path, model_path, ngpu, cfg.seed)), ngpu, n
