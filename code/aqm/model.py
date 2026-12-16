"""Attribution network of Section IV-B (PyTorch).

Input  : Kriging field and variance over the window, (B, W, L, n, n) each; mean wind (B, 2);
         physics prior (B, Nc, W) in ug/s.
Output : presence logits (B, Nc) and strength profiles (B, Nc, W) in ug/s.

Tokens  : one per horizontal patch and frame, carrying all L receptor levels of both
          channels (Eq. (14)).
Encoder : self-attention with the wind-conditioned bias of Eq. (16) (per-head gamma_1, gamma_2).
Decoder : candidate queries cross-attend to the tokens with the same bias (Eq. (17)).
Heads   : localization (Eq. (18)); strength = softplus(prior + W h_k) (Eq. (20)).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def wind_geometry(disp, u, dt, u_min=0.5):
    """disp: (Q, K, 2) displacement (m); u: (B, 2) wind (m/s).
    Returns the directional term cos(u, d) and the transit time in frames, each (B, Q, K).
    Computed once per forward pass and shared by all layers (only gamma differs)."""
    un = torch.clamp(u.norm(dim=-1), min=u_min)                       # (B,)
    dn = disp.norm(dim=-1)                                             # (Q, K)
    cos = torch.einsum("bc,qkc->bqk", u, disp) / (un[:, None, None] * dn.clamp(min=1e-6))
    cos = torch.where(dn[None] > 0, cos, torch.zeros_like(cos))
    transit = dn[None] / (un[:, None, None] * dt)
    return cos, transit


class BiasedAttention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.g1 = nn.Parameter(torch.full((heads,), 0.5))
        self.g2 = nn.Parameter(torch.full((heads,), 0.1))

    def forward(self, xq, xk, geo):
        B, Q, _ = xq.shape
        K = xk.shape[1]
        q = self.q(xq).view(B, Q, self.h, self.dh).transpose(1, 2)
        k = self.k(xk).view(B, K, self.h, self.dh).transpose(1, 2)
        v = self.v(xk).view(B, K, self.h, self.dh).transpose(1, 2)
        logits = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        cos, transit = geo
        g1, g2 = F.softplus(self.g1), F.softplus(self.g2)
        logits = logits + g1[None, :, None, None] * cos[:, None] - g2[None, :, None, None] * transit[:, None]
        att = self.drop(torch.softmax(logits, dim=-1))
        out = (att @ v).transpose(1, 2).reshape(B, Q, -1)
        return self.o(out)


class Block(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = BiasedAttention(d, heads, dropout)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, geo, kv=None):
        h = self.n1(x)
        kvh = h if kv is None else kv
        x = x + self.drop(self.att(h, kvh, geo))
        return x + self.drop(self.ff(self.n2(x)))


def fourier(pos, n=8):
    """pos in [0,1]^2 -> sinusoidal features (.., 4n)."""
    f = 2 ** torch.arange(n, device=pos.device).float() * math.pi
    a = pos[..., None] * f
    return torch.cat([a.sin(), a.cos()], dim=-1).flatten(-2)


class AttributionNet(nn.Module):
    def __init__(self, cfg, cand_xy):
        super().__init__()
        m, d = cfg.model, cfg.domain
        self.cfg = cfg
        self.W, self.L, self.n, self.p = m.window, len(d.flight_levels) + 1, d.lattice_n, m.patch
        assert self.n % self.p == 0, "lattice_n must be a multiple of patch"
        self.np_side = self.n // self.p
        self.P = self.np_side ** 2
        tok_in = 2 * self.L * self.p * self.p
        self.embed = nn.Linear(tok_in, m.d)
        self.e_sp = nn.Parameter(torch.zeros(self.P, m.d))
        self.e_tp = nn.Parameter(torch.zeros(self.W, m.d))
        nn.init.normal_(self.e_sp, std=0.02)
        nn.init.normal_(self.e_tp, std=0.02)
        self.enc = nn.ModuleList([Block(m.d, m.heads, m.dropout) for _ in range(m.layers)])
        self.cand_in = nn.Linear(32 + m.window * (2 if m.adjoint else 1), m.d)
        self.cross = Block(m.d, m.heads, m.dropout)
        self.cand_sa = Block(m.d, m.heads, m.dropout) if m.cand_self_attn else None
        self.loc = nn.Linear(m.d, 1)
        self.str = nn.Linear(m.d, m.window)
        self.temperature = nn.Parameter(torch.ones(1), requires_grad=False)
        # geometry (fixed)
        cs = (torch.arange(self.np_side).float() + 0.5) * (d.Lx / self.np_side)
        X, Y = torch.meshgrid(cs, cs, indexing="ij")
        pc = torch.stack([X.ravel(), Y.ravel()], -1)                                   # (P, 2)
        pc_tok = pc.repeat(self.W, 1)                                                  # (W*P, 2)
        self.register_buffer("disp_tok", pc_tok[:, None, :] - pc_tok[None, :, :])      # x_p - x_q
        cxy = torch.as_tensor(np.asarray(cand_xy)[:, :2], dtype=torch.float32)
        # d measured FROM the candidate TO the patch centre (Sec. IV-B): positive alignment with
        # the wind means the patch lies downwind of the candidate, where its plume is observed
        self.register_buffer("disp_cand", pc_tok[None, :, :] - cxy[:, None, :])        # patch - candidate
        self.register_buffer("cand_pos", cxy / torch.tensor([d.Lx, d.Ly]))
        self.dt = cfg.scen.dt
        self.s_scale = m.s_scale
        self.token_drop = m.token_drop

    def tokens(self, C, V):
        B = C.shape[0]
        x = torch.cat([C / 20.0, torch.log(V + 1e-3) / 5.0], dim=2)                  # (B, W, 2L, n, n)
        x = x.view(B, self.W, 2 * self.L, self.np_side, self.p, self.np_side, self.p)
        x = x.permute(0, 1, 3, 5, 2, 4, 6).reshape(B, self.W, self.P, -1)
        z = self.embed(x) + self.e_sp[None, None] + self.e_tp[None, :, None]
        if self.training and self.token_drop > 0:
            keep = (torch.rand(B, self.W, self.P, 1, device=z.device) > self.token_drop).to(z.dtype)
            z = z * keep / (1 - self.token_drop)
        return z.reshape(B, self.W * self.P, -1)

    def forward(self, C, V, wind, prior):
        z = self.tokens(C, V)
        geo_tok = wind_geometry(self.disp_tok, wind, self.dt)
        for blk in self.enc:
            z = blk(z, geo_tok)
        B = C.shape[0]
        W = self.W
        pr = prior[..., :W] / self.s_scale
        extra = prior[..., W:]                                   # matched-filter feature (already scaled)
        qf = torch.cat([fourier(self.cand_pos)[None].expand(B, -1, -1), pr, extra], dim=-1)
        h = self.cand_in(qf)
        h = self.cross(h, wind_geometry(self.disp_cand, wind, self.dt), kv=z)
        if self.cand_sa is not None:
            # explaining-away among candidates: a strong source accounts for downwind readings of its neighbours
            Q = h.shape[1]
            z0 = h.new_zeros(B, Q, Q)
            h = self.cand_sa(h, (z0, z0))
        logit = self.loc(h).squeeze(-1)
        s = F.softplus(pr + self.str(h)) * self.s_scale
        return logit, s

    @torch.no_grad()
    def mc_predict(self, C, V, wind, prior, passes):
        """MC-dropout averaged, temperature-calibrated presence and mean strengths.
        The `passes` stochastic forward passes run as one batch."""
        was = self.training
        self.train()
        B = C.shape[0]
        rep = lambda x: x.repeat(passes, *([1] * (x.dim() - 1)))
        lg, s = self(rep(C), rep(V), rep(wind), rep(prior))
        self.train(was)
        P = torch.sigmoid(lg / self.temperature).view(passes, B, -1)
        return P.mean(0), s.view(passes, B, *s.shape[1:]).mean(0), P


def binary_entropy(p):
    p = p.clamp(1e-6, 1 - 1e-6)
    return -(p * p.log() + (1 - p) * (1 - p).log())


def attribution_loss(logit, s_hat, presence, rates, cfg):
    m = cfg.model
    p = torch.sigmoid(logit)
    bce = F.binary_cross_entropy_with_logits(logit, presence, reduction="none")
    pt = torch.where(presence > 0.5, p, 1 - p)
    alpha = torch.where(presence > 0.5, torch.full_like(p, m.focal_alpha), torch.full_like(p, 1 - m.focal_alpha))
    focal = (alpha * (1 - pt) ** 2 * bce).mean()
    sc = m.s_scale
    mask = presence[..., None]
    l_str = (torch.abs(s_hat - rates) / sc * mask).sum() / mask.sum().clamp(min=1) / s_hat.shape[-1]
    sparse = p.mean()
    tv = (p[..., None] * torch.abs(s_hat[..., 1:] - s_hat[..., :-1]) / sc).sum(-1).mean()
    return focal + m.alpha_str * l_str + m.alpha_sparse * sparse + m.alpha_tv * tv, dict(
        focal=float(focal.detach()), strength=float(l_str.detach()))
