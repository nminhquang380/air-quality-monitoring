"""MAPPO with parameter-shared actors and a centralized critic (Section IV-D).

Reward r_t = U_{t-1} - U_t, U_t = sum_k H(mbar_k) from the frozen, calibrated
attribution model (Eqs. (23)-(25), (29)).  Invalid actions are masked (Eq. (27)).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .env import N_ACT, SwarmEnv
from .model import binary_entropy


class Attributor:
    """Frozen attribution model + feature construction: gives u_t, U_t and estimates."""

    def __init__(self, model, cfg, device="cpu"):
        self.m, self.cfg, self.dev = model.eval(), cfg, device

    def __call__(self, env: SwarmEnv, prior_kind=None):
        f = env.features(prior_kind)
        t = lambda a: torch.as_tensor(a)[None].to(self.dev)
        p, s, _ = self.m.mc_predict(t(f["C"]), t(f["V"]), t(f["wind"]), t(f["prior"]), self.cfg.model.mc_passes)
        p = p[0].cpu().numpy()
        u = binary_entropy(torch.as_tensor(p)).numpy()
        return dict(p=p, u=u, U=float(u.sum()), s=s[0].cpu().numpy(), prior=f["prior"])


class Actor(nn.Module):
    def __init__(self, od, hid):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(od, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, N_ACT))

    def forward(self, o, mask):
        lg = self.net(o)
        return torch.distributions.Categorical(logits=lg.masked_fill(~mask, -1e9))


class Critic(nn.Module):
    def __init__(self, sd, hid):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(sd, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, 1))

    def forward(self, s):
        return self.net(s).squeeze(-1)


def rollout(env, attr, actor, critic, cfg, comm_aware=True, greedy=False, j=None, record=None, channel=None):
    """comm_aware: link features in the observation; channel: uplink model on (defaults to comm_aware,
    i.e. a comm-agnostic policy is trained with ideal delivery but evaluated with channel=True)."""
    N = cfg.sens.N
    env.reset(j=j, comm=comm_aware if channel is None else channel)
    out = attr(env)
    U_prev = out["U"]
    buf = dict(obs=[], state=[], act=[], logp=[], mask=[], rew=[], val=[])
    for _ in range(env.T):
        o, s = env.observations(out["u"], comm_aware)
        masks = np.stack([env.action_mask(i) for i in range(N)])
        with torch.no_grad():
            dist = actor(torch.as_tensor(o), torch.as_tensor(masks))
            a = dist.probs.argmax(-1) if greedy else dist.sample()
            lp = dist.log_prob(a)
            v = critic(torch.as_tensor(s)[None])[0]
        env.step(a.numpy())
        out = attr(env)
        r = U_prev - out["U"]
        U_prev = out["U"]
        for k, x in zip(("obs", "state", "act", "logp", "mask", "rew", "val"),
                        (o, s, a.numpy(), lp.numpy(), masks, r, float(v))):
            buf[k].append(x)
        if record is not None:
            record(env, out)
    return buf


def gae(rew, val, gamma, lam):
    T = len(rew)
    adv = np.zeros(T)
    last = 0.0
    for t in reversed(range(T)):
        nv = val[t + 1] if t + 1 < T else 0.0
        delta = rew[t] + gamma * nv - val[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + np.asarray(val)


def train_mappo(env, attr, cfg, log=print, comm_aware=True):
    m = cfg.marl
    actor = Actor(SwarmEnv.obs_dim(cfg), m.hidden)
    critic = Critic(SwarmEnv.state_dim(cfg), m.hidden)
    oa = torch.optim.Adam(actor.parameters(), lr=m.lr_actor)
    oc = torch.optim.Adam(critic.parameters(), lr=m.lr_critic)
    hist = []
    ep = 0
    while ep < m.episodes:
        batch = []
        for _ in range(m.episodes_per_update):
            b = rollout(env, attr, actor, critic, cfg, comm_aware=comm_aware)
            adv, ret = gae(b["rew"], b["val"], m.gamma, m.gae_lambda)
            b["adv"], b["ret"] = adv, ret
            batch.append(b)
            hist.append(float(np.sum(b["rew"])))
            ep += 1
        O = torch.as_tensor(np.concatenate([np.stack(b["obs"]).reshape(-1, SwarmEnv.obs_dim(cfg)) for b in batch]))
        Mk = torch.as_tensor(np.concatenate([np.stack(b["mask"]).reshape(-1, N_ACT) for b in batch]))
        A = torch.as_tensor(np.concatenate([np.stack(b["act"]).ravel() for b in batch]))
        LP = torch.as_tensor(np.concatenate([np.stack(b["logp"]).ravel() for b in batch]))
        N = cfg.sens.N
        ADV = torch.as_tensor(np.concatenate([np.repeat(b["adv"], N) for b in batch]), dtype=torch.float32)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        S = torch.as_tensor(np.concatenate([np.stack(b["state"]) for b in batch]))
        RET = torch.as_tensor(np.concatenate([b["ret"] for b in batch]), dtype=torch.float32)
        for _ in range(m.ppo_epochs):
            dist = actor(O, Mk)
            ratio = torch.exp(dist.log_prob(A) - LP)
            l_pi = -torch.min(ratio * ADV, torch.clamp(ratio, 1 - m.clip, 1 + m.clip) * ADV).mean()
            l_ent = -dist.entropy().mean()
            oa.zero_grad()
            (l_pi + m.entropy_coef * l_ent).backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            oa.step()
            l_v = ((critic(S) - RET) ** 2).mean()
            oc.zero_grad()
            l_v.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
            oc.step()
        log(f"[mappo{'-comm' if comm_aware else '-nocomm'}] episodes {ep}/{m.episodes} "
            f"mean return (last {m.episodes_per_update}) {np.mean(hist[-m.episodes_per_update:]):.3f}")
    return actor, critic, hist
