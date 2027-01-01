"""End-to-end pipeline (Algorithm 1).

  python -m aqm.pipeline bank     --preset quick      # ground-truth scenario banks (FV3D)
  python -m aqm.pipeline dataset  --preset quick      # supervised samples from randomized trajectories
  python -m aqm.pipeline train    --preset quick      # attribution model + temperature calibration
  python -m aqm.pipeline report   --preset quick      # re-score an existing attr.pt (AP vs physics prior), no training
  python -m aqm.pipeline diagnose --preset quick      # AP on sources the readings actually saw (observability)
  python -m aqm.pipeline marl     --preset quick      # MAPPO (comm-aware and comm-agnostic)
  python -m aqm.pipeline evaluate --preset quick      # policies x scenarios -> metrics.csv, summary
  python -m aqm.pipeline all      --preset quick

Overrides: --set key=value (e.g. --set marl.episodes=200 --set chan.D_bits=2e6).
Outputs go to cfg.out_dir (results/<preset>).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from .config import apply_overrides, from_dict, preset, to_dict
from .env import SwarmEnv
from .marl import Actor, rollout, train_mappo
from .metrics import ospa, precision_recall
from .model import AttributionNet, attribution_loss
from .scenario import Bank, build_bank


def _log(cfg):
    path = os.path.join(cfg.out_dir, "log.txt")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(path, "a") as f:
            f.write(line + "\n")
    return log


# ------------------------------------------------------------------ stage 0: banks
def cmd_bank(cfg, log):
    t0 = time.time()
    s = cfg.seed * 100000
    for split, n, off in (("train", cfg.n_train_scen, 0), ("val", cfg.n_val_scen, 50000), ("test", cfg.n_test_scen, 90000)):
        build_bank(cfg, range(s + off, s + off + n), os.path.join(cfg.out_dir, f"bank_{split}.npz"),
                   workers=cfg.workers, verbose=False)
        log(f"bank {split}: {n} scenarios")
    log(f"banks done in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------ stage 1a: dataset
def behaviour_actions(env, kind, state, rng):
    acts = []
    for i in range(env.cfg.sens.N):
        mask = env.action_mask(i)
        if kind == "random":
            a = rng.choice(np.flatnonzero(mask))
        else:                                          # sticky / level: keep heading with prob 0.8
            prev = state.get(i, rng.integers(1, 9))
            a = prev if (mask[prev] and rng.random() < 0.8) else rng.choice(np.flatnonzero(mask[:9]) if mask[:9].any() else np.flatnonzero(mask))
            if kind == "sticky" and rng.random() < 0.15 and (mask[9] or mask[10]):
                a = rng.choice([k for k in (9, 10) if mask[k]])
            state[i] = a if 1 <= a <= 8 else state.get(i, prev)
        acts.append(int(a))
    return acts


def collect(env, j, rng, kind, every=2):
    env.reset(j=j)
    st, out = {}, []
    for _ in range(env.T):
        env.step(behaviour_actions(env, kind, st, rng))
        if env.t >= 2 and (env.T - env.t) % every == 0:
            f, y = env.features(), env.targets()
            out.append({**f, **y})
    return out


_W = {}


def _worker_init(cfg_dict, bank_path):
    cfg = from_dict(cfg_dict)
    _W["cfg"], _W["bank"] = cfg, Bank(bank_path, cfg)


def _collect_job(args):
    j, seed = args
    cfg, bank = _W["cfg"], _W["bank"]
    rng = np.random.default_rng(seed)
    env = SwarmEnv(cfg, bank, rng)
    out = []
    for r in range(cfg.traj_per_scen):
        out += collect(env, j, rng, ("random", "sticky", "level")[r % 3])
    return out


def _save_shard(S, path):
    arr = {k: np.stack([s[k] for s in S]) for k in S[0]}
    arr["C"], arr["V"] = arr["C"].astype(np.float16), arr["V"].astype(np.float16)
    np.savez(path, **arr)


def cmd_dataset(cfg, log, shard_size=4000, splits=("train", "val"), tag=None):
    """Supervised samples from randomized trajectories, in parallel over scenarios
    (cfg.workers processes), written as shards data_<split>_<k>.npz (data_<tag>_<k>.npz if tag is given)."""
    from concurrent.futures import ProcessPoolExecutor
    import glob
    t0 = time.time()
    for split in splits:
        name = tag or split
        for f in glob.glob(os.path.join(cfg.out_dir, f"data_{name}_*.npz")):
            os.remove(f)
        bank_path = os.path.join(cfg.out_dir, f"bank_{split}.npz")
        nscen = len(np.load(bank_path)["seeds"])
        jobs = [(j, cfg.seed * 7919 + 13 * j + (0 if split == "train" else 10 ** 6)) for j in range(nscen)]
        buf, k, total = [], 0, 0
        if cfg.workers > 1:
            ex = ProcessPoolExecutor(cfg.workers, initializer=_worker_init, initargs=(to_dict(cfg), bank_path))
            it = ex.map(_collect_job, jobs, chunksize=max(1, len(jobs) // (8 * cfg.workers)))
        else:
            _worker_init(to_dict(cfg), bank_path)
            it = map(_collect_job, jobs)
        for n_done, res in enumerate(it, 1):
            buf += res
            if len(buf) >= shard_size:
                _save_shard(buf, os.path.join(cfg.out_dir, f"data_{name}_{k}.npz"))
                total += len(buf)
                buf, k = [], k + 1
            if n_done % max(1, len(jobs) // 10) == 0:
                log(f"dataset {split}: {n_done}/{len(jobs)} scenarios")
        if buf:
            _save_shard(buf, os.path.join(cfg.out_dir, f"data_{name}_{k}.npz"))
            total += len(buf)
        if cfg.workers > 1:
            ex.shutdown()
        log(f"dataset {split}: {total} samples")
    log(f"dataset done in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------ stage 1b: training
def _tensors(out_dir, split, dev):
    import glob
    files = sorted(glob.glob(os.path.join(out_dir, f"data_{split}_*.npz")))
    zs = [np.load(f) for f in files]
    keys = ("C", "V", "wind", "prior", "presence", "rates")
    # keep the big arrays on the host (float16) and move mini-batches to the device
    return [torch.as_tensor(np.concatenate([z[k] for z in zs]).astype(np.float16 if k in ("C", "V") else np.float32))
            for k in keys]


def _to(batch, dev):
    if str(dev).startswith("cuda"):
        return [b.pin_memory().to(dev, non_blocking=True).float() for b in batch]
    return [b.float() for b in batch]


def load_model(cfg, dev="cpu"):
    bank = Bank(os.path.join(cfg.out_dir, "bank_test.npz"), cfg)
    net = AttributionNet(cfg, bank.cand).to(dev)
    net.load_state_dict(torch.load(os.path.join(cfg.out_dir, "attr.pt"), map_location="cpu"))
    return net


@torch.no_grad()
def _predict(net, data, dev, bs, amp=False):
    net.eval()
    L, S, P, R = [], [], [], []
    for b in range(0, data[0].shape[0], bs):
        C, V, wd, pr, pres, rates = _to([x[b:b + bs] for x in data], dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            lg, s = net(C, V, wd, pr)
        L.append(lg.float()), S.append(s.float()), P.append(pres), R.append(rates)
    return torch.cat(L), torch.cat(S), torch.cat(P), torch.cat(R)


def _detection(prob, pres, thr):
    pred = (prob >= thr).float()
    tp = (pred * pres).sum()
    return float(tp / pred.sum().clamp(min=1)), float(tp / pres.sum().clamp(min=1))


def _avg_precision(score, y):
    """area under the precision-recall curve (step-wise AP); threshold-free, invariant to temperature."""
    score, y = score.detach().flatten().float().cpu(), y.detach().flatten().float().cpu()
    order = torch.argsort(score, descending=True)
    y = y[order]
    tp = torch.cumsum(y, 0)
    prec = tp / torch.arange(1, len(y) + 1, dtype=torch.float32)
    return float((prec * y).sum() / y.sum().clamp(min=1))


def _best_f1(prob, y):
    """threshold on the validation set that maximises F1 -> (thr, prec, rec, f1)."""
    prob, y = prob.detach().flatten().float().cpu(), y.detach().flatten().float().cpu()
    order = torch.argsort(prob, descending=True)
    ps, ys = prob[order], y[order]
    tp = torch.cumsum(ys, 0)
    k = torch.arange(1, len(ys) + 1, dtype=torch.float32)
    prec, rec = tp / k, tp / ys.sum().clamp(min=1)
    f1 = 2 * prec * rec / (prec + rec).clamp(min=1e-12)
    i = int(torch.argmax(f1))
    return float(ps[i]), float(prec[i]), float(rec[i]), float(f1[i])


def _f1(p, r):
    return 2 * p * r / max(p + r, 1e-12)


def _prior_reference(cfg, va):
    """the physics prior alone: continuous score = mean prior rate, rule = same as in evaluation."""
    score = va[3][..., :cfg.model.window].mean(-1)
    p0, r0 = _detection((score >= 0.25 * cfg.scen.rate_min).float(), va[4], 0.5)
    return dict(prior_ap=_avg_precision(score, va[4]), prior_prec=p0, prior_rec=r0, prior_f1=_f1(p0, r0))


def _save_cfg(cfg):
    with open(os.path.join(cfg.out_dir, "config.json"), "w") as f:
        json.dump(to_dict(cfg), f, indent=1)


def _finalise_attr(cfg, log, net, va, dev, amp, extra=None):
    """temperature scaling (Guo et al., 2017), F1-optimal threshold on val, metrics -> attr_metrics.json."""
    m = cfg.model
    lg, s, vp, vr = _predict(net, va, dev, 2 * m.batch, amp)
    lg, s, vp, vr = lg.float().cpu(), s.float().cpu(), vp.cpu(), vr.cpu()
    grid = torch.logspace(-1, 1, 81)
    nll = torch.stack([torch.nn.functional.binary_cross_entropy_with_logits(lg / T, vp) for T in grid])
    T = float(grid[int(torch.argmin(nll))])
    net.temperature.data = torch.tensor([T])
    torch.save(net.state_dict(), os.path.join(cfg.out_dir, "attr.pt"))
    prob = torch.sigmoid(lg / T)
    p05, r05 = _detection(prob, vp, 0.5)
    thr, pf, rf, f1 = _best_f1(prob, vp)
    mask = vp[..., None]
    smae = float((torch.abs(s - vr) / m.s_scale * mask).sum() / mask.sum().clamp(min=1) / s.shape[-1])
    ref = _prior_reference(cfg, va)
    res = dict(temperature=T, val_nll_T1=float(nll[40]), val_nll=float(nll.min()), base_rate=float(vp.mean()),
               net_ap=_avg_precision(lg, vp), net_prec_at_0p5=p05, net_rec_at_0p5=r05, net_f1_at_0p5=_f1(p05, r05),
               det_thresh=thr, net_prec=pf, net_rec=rf, net_f1=f1, strength_mae=smae, **ref, **(extra or {}))
    log(f"[attr] temperature T = {T:.3f} (val NLL {res['val_nll_T1']:.4f} -> {res['val_nll']:.4f})")
    log(f"[attr] val AP: network {res['net_ap']:.3f} | physics prior {res['prior_ap']:.3f} | "
        f"chance {res['base_rate']:.3f}")
    log(f"[attr] val F1: network {f1:.3f} (thr {thr:.3f}: prec {pf:.2f} rec {rf:.2f}) | "
        f"physics prior {ref['prior_f1']:.3f} (prec {ref['prior_prec']:.2f} rec {ref['prior_rec']:.2f})")
    if T in (float(grid[0]), float(grid[-1])):
        log("[attr] WARNING: temperature at the edge of the search range; the model is badly miscalibrated")
    verdict = "BEATS" if res["net_ap"] > 1.1 * res["prior_ap"] else "DOES NOT clearly beat"
    log(f"[attr] verdict: network {verdict} the physics prior (AP ratio {res['net_ap'] / max(res['prior_ap'], 1e-9):.2f})")
    # evaluation uses the val-selected threshold, not a fixed 0.5 (base rate is ~5 %)
    m.det_thresh = thr
    _save_cfg(cfg)
    # calibrated val predictions in the fixed order of data_val_*.npz, for the independent scorer (agent/score.py)
    np.savez(os.path.join(cfg.out_dir, "val_predictions.npz"), prob=prob.numpy().astype(np.float32),
             presence=vp.numpy().astype(np.float32), prior_score=va[3][..., :cfg.model.window].mean(-1).numpy().astype(np.float32))
    with open(os.path.join(cfg.out_dir, "attr_metrics.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def cmd_train(cfg, log):
    m = cfg.model
    dev = cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
    amp = dev.startswith("cuda")
    tr = _tensors(cfg.out_dir, "train", dev)
    va = _tensors(cfg.out_dir, "val", dev)
    bank = Bank(os.path.join(cfg.out_dir, "bank_train.npz"), cfg)
    net = AttributionNet(cfg, bank.cand).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=m.lr, weight_decay=m.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=m.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    n = tr[0].shape[0]
    log(f"[attr] {n} training samples, {va[0].shape[0]} validation samples, device {dev}, AMP {amp}")
    # reference: the physics prior alone on the validation set (same detection rule as evaluation)
    ref = _prior_reference(cfg, va)
    log(f"[attr] physics-prior-only reference on val: AP {ref['prior_ap']:.3f}, precision {ref['prior_prec']:.2f} "
        f"recall {ref['prior_rec']:.2f} (base rate of active candidates {float(va[4].mean()):.3f})")
    # model selection / early stopping on validation AP of the presence head: the total loss is dominated by the
    # strength term, which overfits first and used to stop training while detection was still improving
    best, bad, best_ep, hist = -1.0, 0, 0, []
    for ep in range(m.epochs):
        net.train()
        perm = torch.randperm(n)
        tot = 0.0
        for b in range(0, n, m.batch):
            idx = perm[b:b + m.batch]
            C, V, wd, pr, pres, rates = _to([x[idx] for x in tr], dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                lg, s = net(C, V, wd, pr)
            loss, _ = attribution_loss(lg.float(), s.float(), pres, rates, cfg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach()) * len(idx)
        sched.step()
        lg, s, vp, vr = _predict(net, va, dev, 2 * m.batch, amp)
        with torch.no_grad():
            vl, parts = attribution_loss(lg, s, vp, vr, cfg)
        ap = _avg_precision(lg, vp)
        _, _, _, f1 = _best_f1(torch.sigmoid(lg), vp)
        hist.append(dict(epoch=ep + 1, train=tot / n, val=float(vl), focal=parts["focal"],
                         strength=parts["strength"], ap=ap, f1=f1))
        improved = ap > best + 1e-4
        if improved:
            best, bad, best_ep = ap, 0, ep + 1
            torch.save(net.state_dict(), os.path.join(cfg.out_dir, "attr.pt"))
        else:
            bad += 1
        log(f"[attr] epoch {ep + 1}/{m.epochs} train {tot / n:.4f} val {float(vl):.4f} "
            f"(focal {parts['focal']:.4f}, strength {parts['strength']:.3f}) val AP {ap:.3f} best-F1 {f1:.3f}"
            f"{' *' if improved else ''}")
        if bad >= m.patience:
            log(f"[attr] early stop: no validation improvement for {m.patience} epochs")
            break
    net.load_state_dict(torch.load(os.path.join(cfg.out_dir, "attr.pt"), map_location="cpu"))
    import pandas as pd
    pd.DataFrame(hist).to_csv(os.path.join(cfg.out_dir, "train_history.csv"), index=False)
    _finalise_attr(cfg, log, net, va, dev, amp, extra=dict(best_epoch=best_ep, epochs_run=len(hist)))


def cmd_report(cfg, log):
    """re-score an existing attr.pt on val (AP, F1 vs physics prior), re-calibrate, pick the threshold. No training."""
    dev = cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
    amp = dev.startswith("cuda")
    va = _tensors(cfg.out_dir, "val", dev)
    net = load_model(cfg, dev)
    _finalise_attr(cfg, log, net, va, dev, amp)


def cmd_diagnose(cfg, log, snr_min=2.0):
    """Why is attribution AP low? Re-collect the validation scenarios with per-candidate observability (SNR of the
    best single reading) and score network and physics prior (i) on all active sources and (ii) only on sources
    that some delivered reading in the window actually saw. Writes diag_metrics.json and diag_by_t.csv."""
    import glob
    import pandas as pd
    files = sorted(glob.glob(os.path.join(cfg.out_dir, "data_val_*.npz")))
    if not (files and "snr" in np.load(files[0]).files):        # datasets built before snr was stored
        if not glob.glob(os.path.join(cfg.out_dir, "data_valdiag_*.npz")):
            cmd_dataset(cfg, log, splits=("val",), tag="valdiag")
        files = sorted(glob.glob(os.path.join(cfg.out_dir, "data_valdiag_*.npz")))
    zs = [np.load(f) for f in files]
    get = lambda k: np.concatenate([z[k] for z in zs])
    dev = cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
    amp = dev.startswith("cuda")
    data = [torch.as_tensor(get(k).astype(np.float16 if k in ("C", "V") else np.float32))
            for k in ("C", "V", "wind", "prior", "presence", "rates")]
    snr, tt = torch.as_tensor(get("snr")), get("t").astype(int)
    net = load_model(cfg, dev)
    lg, _, pres, _ = _predict(net, data, dev, 2 * cfg.model.batch, amp)
    lg, pres = lg.float().cpu(), pres.cpu()
    prob = torch.sigmoid(lg / float(net.temperature))
    pscore = data[3][..., :cfg.model.window].mean(-1)
    obs = snr >= snr_min
    keep = ~((pres > 0.5) & ~obs)                 # drop unobservable positives, keep every negative
    neg_obs = float(obs[pres < 0.5].float().mean())

    def scores(mask):
        return dict(net_ap=_avg_precision(prob[mask], pres[mask]), prior_ap=_avg_precision(pscore[mask], pres[mask]),
                    chance=float(pres[mask].mean()), net_f1=_best_f1(prob[mask], pres[mask])[3],
                    prior_f1=_best_f1(pscore[mask], pres[mask])[3])
    res = dict(snr_min=snr_min, n_samples=int(len(tt)),
               frac_active_observable=float(obs[pres > 0.5].float().mean()),
               frac_inactive_with_snr=neg_obs,
               median_snr_active=float(snr[pres > 0.5].median()),
               all={**scores(torch.ones_like(pres, dtype=torch.bool))},
               observable_only={**scores(keep)})
    rows = []
    for t in np.unique(tt):
        m = torch.as_tensor(tt == t)[:, None].expand_as(pres)
        rows.append(dict(t=int(t), frac_active_observable=float(obs[m & (pres > 0.5)].float().mean()),
                         net_ap=_avg_precision(prob[m], pres[m]), prior_ap=_avg_precision(pscore[m], pres[m]),
                         net_ap_obs=_avg_precision(prob[m & keep], pres[m & keep]),
                         prior_ap_obs=_avg_precision(pscore[m & keep], pres[m & keep])))
    pd.DataFrame(rows).to_csv(os.path.join(cfg.out_dir, "diag_by_t.csv"), index=False)
    with open(os.path.join(cfg.out_dir, "diag_metrics.json"), "w") as f:
        json.dump(res, f, indent=1)
    log(f"[diag] {res['n_samples']} val samples; active sources observable (SNR >= {snr_min}): "
        f"{res['frac_active_observable']:.2f}; median SNR of active sources {res['median_snr_active']:.2f}")
    for k in ("all", "observable_only"):
        r = res[k]
        log(f"[diag] {k:16s} AP network {r['net_ap']:.3f} | prior {r['prior_ap']:.3f} | chance {r['chance']:.3f};"
            f" best F1 network {r['net_f1']:.3f} | prior {r['prior_f1']:.3f}")


# ------------------------------------------------------------------ stage 2: MARL
def cmd_marl(cfg, log):
    from .parallel import make_pool
    pool, ngpu, nw = make_pool(cfg, os.path.join(cfg.out_dir, "bank_train.npz"), os.path.join(cfg.out_dir, "attr.pt"),
                               workers=min(cfg.workers, cfg.marl.episodes_per_update))
    log(f"[mappo] {nw} rollout workers, {ngpu} GPU(s) for the attribution model")
    try:
        for aware in (True, False):
            actor, critic, hist = train_mappo(pool, cfg, log=log, comm_aware=aware,
                                              seed0=cfg.seed * 1000 + (0 if aware else 500))
            tag = "comm" if aware else "nocomm"
            torch.save(actor.state_dict(), os.path.join(cfg.out_dir, f"actor_{tag}.pt"))
            np.savetxt(os.path.join(cfg.out_dir, f"returns_{tag}.csv"), hist, delimiter=",")
    finally:
        pool.shutdown()


# ------------------------------------------------------------------ evaluation
class ScriptedPolicy:
    """lawnmower / random / greedy baselines with the same action set and masks."""

    def __init__(self, kind, cfg, rng):
        self.kind, self.cfg, self.rng, self.state = kind, cfg, rng, {}

    def act(self, env, u):
        acts = []
        for i in range(self.cfg.sens.N):
            mask = env.action_mask(i)
            if self.kind == "random":
                a = int(self.rng.choice(np.flatnonzero(mask)))
            elif self.kind == "lawnmower":
                h = self.state.setdefault(i, 1 if i % 2 == 0 else 5)       # east / west lanes
                if not mask[h]:
                    h = 5 if h == 1 else 1
                    self.state[i] = h
                    a = 3 if mask[3] else (7 if mask[7] else 0)          # step north/south to next lane
                else:
                    a = h
            else:                                                       # greedy: towards max-u candidate
                k = int(np.argmax(u + 1e-3 * self.rng.random(len(u))))
                tgt = env.cand[k]
                wp = env.waypoints(i)
                dd = np.linalg.norm(wp[:, :2] - tgt[:2], axis=1) + 0.01 * np.abs(wp[:, 2] - env.hmin)
                dd[~mask] = np.inf
                a = int(np.argmin(dd))
            acts.append(a)
        return acts


def crb_efficiency(env, s_hat, active):
    """Efficiency of the window-averaged strength estimates w.r.t. the oracle CRB
    (true support and true wind; Sec. V-B).  The time-resolved profile is not used
    because the emissions of the last frames have not reached any receptor yet,
    which makes their Fisher information singular by construction."""
    sysw = env.window_system(true_wind=True)
    if sysw is None or len(active) == 0:
        return np.nan, np.nan
    Nc, W = env.Nc, env.W
    A = sum(sysw["A"][:, w * Nc + active] for w in range(W))            # (n, K): constant-in-window rates
    var = np.array([env.sp.sigma0 ** 2 + (env.sp.kappa * c) ** 2 if u >= 0 else env.cfg.sens.sigma_st ** 2
                    for c, u in zip(sysw["ctrue"], sysw["ouav"])])
    F = A.T @ (A / var[:, None])
    if np.linalg.cond(F) > 1e12:            # an active source is not observed at all: bound undefined
        return np.nan, np.inf
    crb = np.linalg.inv(F)
    truth = env.targets()["rates"][active].mean(1)
    est = s_hat[active].mean(1)
    rmse = np.sqrt(np.mean((est - truth) ** 2))
    bound = np.sqrt(np.trace(crb) / len(active))
    if bound > 0.5 * np.mean(truth):        # readings barely inform the strengths: a biased (regularized)
        return np.nan, float(bound)          # estimator can beat the unbiased bound, so efficiency is not reported
    return float(rmse / bound), float(bound)


def evaluate_one(cfg, bank, attr, j, pol, actor_state):
    """One (scenario, policy) episode with the uplink on; returns a metrics row."""
    rng = np.random.default_rng(1000 + j)                    # same initial positions / noise per scenario
    env = SwarmEnv(cfg, bank, rng)
    truth_xy = bank.cand[bank.active[j], :2]
    spacing = (cfg.domain.Lx - 2 * cfg.domain.cand_margin) / max(cfg.domain.n_cand_side - 1, 1)
    eps = 0.5 * spacing
    traj = dict(ospa=[], U=[])

    def rec(env_, out):
        est = np.flatnonzero(out["p"] >= cfg.model.det_thresh)
        traj["ospa"].append(ospa(bank.cand[est, :2], truth_xy, c=500.0))
        traj["U"].append(out["U"])
    if pol.startswith("mappo"):
        actor = Actor(SwarmEnv.obs_dim(cfg), cfg.marl.hidden)
        actor.load_state_dict(actor_state)
        rollout(env, attr, actor, None, cfg, comm_aware=(pol == "mappo_comm"), channel=True, greedy=True,
                j=j, record=rec)
    else:
        sp = ScriptedPolicy(pol, cfg, rng)
        env.reset(j=j, comm=True)
        out = attr(env)
        for _ in range(env.T):
            env.step(sp.act(env, out["u"]))
            out = attr(env)
            rec(env, out)
    out = attr(env)
    est = np.flatnonzero(out["p"] >= cfg.model.det_thresh)
    prec, recall = precision_recall(est, bank.active[j])
    tgt = env.targets()
    act = bank.active[j]
    s_err = float(np.linalg.norm(out["s"][act] - tgt["rates"][act]) / np.linalg.norm(tgt["rates"][act]))
    pr_est = np.flatnonzero(out["prior"][:, :cfg.model.window].mean(1) >= 0.25 * cfg.scen.rate_min)     # physics prior alone
    eff, bound = crb_efficiency(env, out["s"], act)
    tid = next((k + 1 for k, v in enumerate(traj["ospa"]) if v <= eps), np.nan)
    st = env.uplink.stats
    return dict(scenario=j, policy=pol, K=len(act), ospa=traj["ospa"][-1], T_id=tid,
                U_T=traj["U"][-1], precision=prec, recall=recall, strength_rel_err=s_err,
                crb_eff=eff, crb_bound=bound,
                ospa_prior_only=ospa(bank.cand[pr_est, :2], truth_xy, c=500.0),
                delivered_ratio=st["delivered"] / max(st["sent"], 1),
                mean_alt=float(np.mean(env.alt_log)))


def cmd_evaluate(cfg, log):
    from .parallel import eval_task, make_pool
    bank_path = os.path.join(cfg.out_dir, "bank_test.npz")
    nscen = len(np.load(bank_path)["seeds"])
    pols, states = ["lawnmower", "random", "greedy"], {}
    for tag in ("comm", "nocomm"):
        p = os.path.join(cfg.out_dir, f"actor_{tag}.pt")
        if os.path.exists(p):
            states[f"mappo_{tag}"] = torch.load(p, map_location="cpu")
            pols.append(f"mappo_{tag}")
    tasks = [(j, pol, states.get(pol)) for j in range(nscen) for pol in pols]
    pool, ngpu, nw = make_pool(cfg, bank_path, os.path.join(cfg.out_dir, "attr.pt"),
                               workers=min(cfg.workers, len(tasks)))
    log(f"[eval] {len(tasks)} episodes on {nw} workers, {ngpu} GPU(s)")
    rows = []
    try:
        for k, r in enumerate(pool.map(eval_task, tasks), 1):
            rows.append(r)
            if k % max(1, len(tasks) // 10) == 0:
                log(f"[eval] {k}/{len(tasks)} episodes")
    finally:
        pool.shutdown()
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(cfg.out_dir, "metrics.csv"), index=False)
    summ = df.groupby("policy").agg(
        ospa=("ospa", "mean"), T_id=("T_id", lambda x: np.nanmean(x) if np.isfinite(x).any() else np.nan),
        id_rate=("T_id", lambda x: np.isfinite(x).mean()), U_T=("U_T", "mean"),
        precision=("precision", "mean"), recall=("recall", "mean"),
        strength_err=("strength_rel_err", "mean"), crb_eff=("crb_eff", "median"),
        ospa_prior=("ospa_prior_only", "mean"), delivered=("delivered_ratio", "mean"),
        mean_alt=("mean_alt", "mean"))
    summ.to_csv(os.path.join(cfg.out_dir, "summary.csv"))
    log("\n" + summ.round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["bank", "dataset", "train", "report", "diagnose", "marl", "evaluate", "all"])
    ap.add_argument("--preset", default="quick")
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()
    cfg = apply_overrides(preset(args.preset), args.set)
    os.makedirs(cfg.out_dir, exist_ok=True)
    cfg_path = os.path.join(cfg.out_dir, "config.json")
    if args.stage in ("bank", "all") or not os.path.exists(cfg_path):
        with open(cfg_path, "w") as f:
            json.dump(to_dict(cfg), f, indent=1)
    else:
        # the data stages fix domain / scenario / sensing / channel / model geometry: keep them from config.json.
        # The training stage takes the optimisation and MARL settings from the current preset, so a code update
        # (e.g. early stopping, episodes per update) applies without rebuilding the bank and dataset.
        saved = from_dict(json.load(open(cfg_path)))
        # physics-prior / operator settings are code-level choices, not data geometry: always take them from the
        # current preset (a stale config.json silently kept mu_prior = 0.3 in iteration 20 of the agent loop)
        for k in ("prior", "mu_prior", "prior_lookback", "prior_span", "adjoint",
                  "puff_stability", "puff_sigma_scale", "puff_sigma0"):
            if hasattr(cfg.model, k):
                setattr(saved.model, k, getattr(cfg.model, k))
        if args.stage == "train":
            fresh = cfg
            for k in ("epochs", "patience", "weight_decay", "lr", "batch", "alpha_str", "focal_alpha",
                      "alpha_sparse", "alpha_tv", "dropout", "token_drop", "d", "layers", "heads", "mc_passes", "det_thresh"):
                setattr(saved.model, k, getattr(fresh.model, k))
            saved.marl, saved.workers, saved.device = fresh.marl, fresh.workers, fresh.device
        cfg = apply_overrides(saved, args.set)
        if args.stage in ("dataset", "train"):
            with open(cfg_path, "w") as f:
                json.dump(to_dict(cfg), f, indent=1)
    torch.manual_seed(cfg.seed)
    log = _log(cfg)
    stages = ["bank", "dataset", "train", "marl", "evaluate"] if args.stage == "all" else [args.stage]
    for st in stages:
        t0 = time.time()
        log(f"=== stage {st} ===")
        {"bank": cmd_bank, "dataset": cmd_dataset, "train": cmd_train, "report": cmd_report, "diagnose": cmd_diagnose, "marl": cmd_marl,
         "evaluate": cmd_evaluate}[st](cfg, log)
        log(f"=== stage {st} finished in {time.time() - t0:.0f}s ===")


if __name__ == "__main__":
    main()
