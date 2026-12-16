"""Independent scorer for the agent loop. PROTECTED: loop.sh restores this file after every agent session.

    python3 agent/score.py results/dev        -> prints JSON, writes results/dev/score.json, updates agent/best.json

Reads only results/<out>/val_predictions.npz (written by the train stage) and the snr field of data_val_*.npz.
AP / F1 are re-implemented here in numpy so that edits to aqm/ cannot change how the result is measured.
"""
import glob
import json
import os
import sys
import time

import numpy as np

GATE = dict(ap_all=0.40, ap_obs=0.50, ratio_vs_prior=1.2)   # stop criterion (see PROGRAM.md)
SNR_MIN = 2.0


def ap(score, y):
    score, y = np.asarray(score, float).ravel(), np.asarray(y, float).ravel()
    if y.sum() == 0:
        return float("nan")
    o = np.argsort(-score, kind="stable")
    y = y[o]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def best_f1(score, y):
    score, y = np.asarray(score, float).ravel(), np.asarray(y, float).ravel()
    o = np.argsort(-score, kind="stable")
    y = y[o]
    tp = np.cumsum(y)
    prec, rec = tp / np.arange(1, len(y) + 1), tp / max(y.sum(), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(f1.max())


def main(out):
    p = np.load(os.path.join(out, "val_predictions.npz"))
    prob, pres, prior = p["prob"], p["presence"], p["prior_score"]
    files = sorted(glob.glob(os.path.join(out, "data_val_*.npz")))
    zs = [np.load(f) for f in files]
    pres_data = np.concatenate([z["presence"] for z in zs])
    assert pres_data.shape == pres.shape and np.array_equal(pres_data, pres), \
        "val_predictions.npz does not match data_val_*.npz (order or labels changed)"
    res = dict(time=time.strftime("%Y-%m-%d %H:%M"), n=int(len(pres)), base_rate=float(pres.mean()),
               ap_all=ap(prob, pres), ap_prior_all=ap(prior, pres), f1_all=best_f1(prob, pres))
    if "snr" in zs[0].files:
        snr = np.concatenate([z["snr"] for z in zs])
        keep = ~((pres > 0.5) & (snr < SNR_MIN))
        res.update(frac_observable=float((snr[pres > 0.5] >= SNR_MIN).mean()),
                   ap_obs=ap(prob[keep], pres[keep]), ap_prior_obs=ap(prior[keep], pres[keep]),
                   f1_obs=best_f1(prob[keep], pres[keep]))
    res["ratio_vs_prior"] = res["ap_all"] / max(res["ap_prior_all"], 1e-9)
    res["gate_passed"] = bool(res["ap_all"] >= GATE["ap_all"] and res.get("ap_obs", 0) >= GATE["ap_obs"]
                              and res["ratio_vs_prior"] >= GATE["ratio_vs_prior"])
    with open(os.path.join(out, "score.json"), "w") as f:
        json.dump(res, f, indent=1)
    best_p = os.path.join(os.path.dirname(__file__), "best.json")
    best = json.load(open(best_p)) if os.path.exists(best_p) else {}
    if res["ap_all"] > best.get("ap_all", -1):
        res["commit"] = os.popen("git rev-parse --short HEAD").read().strip()
        json.dump(res, open(best_p, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/dev")
