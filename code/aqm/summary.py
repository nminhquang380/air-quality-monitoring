"""Collect whatever a run has produced into results/<mode>/summary.md (human-readable) and summary_all.csv.

    python -m aqm.summary results/full

Works after any subset of stages: sections whose files are missing are skipped.
"""
import json
import os
import sys

import numpy as np
import pandas as pd


def _fmt(v):
    return f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)


def _table(df):
    try:
        return df.to_markdown(index=False)
    except ImportError:          # tabulate not installed
        return "```\n" + df.to_string(index=False) + "\n```"


def main(out):
    md, rows = [f"# Run summary: `{out}`", ""], []

    cfg_p = os.path.join(out, "config.json")
    if os.path.exists(cfg_p):
        c = json.load(open(cfg_p))
        md += ["## Config (key settings)", "",
               f"- scenarios train/val/test: {c.get('n_train_scen')}/{c.get('n_val_scen')}/{c.get('n_test_scen')}, "
               f"trajectories per scenario {c.get('traj_per_scen')}",
               f"- UAVs N = {c['sens'].get('N')}, K_max = {c['scen'].get('K_max')}, T = {c['scen'].get('T')}",
               f"- model d={c['model'].get('d')} layers={c['model'].get('layers')} heads={c['model'].get('heads')} "
               f"lr={c['model'].get('lr')} wd={c['model'].get('weight_decay')} det_thresh={_fmt(c['model'].get('det_thresh'))}",
               f"- MARL episodes {c['marl'].get('episodes')}, per update {c['marl'].get('episodes_per_update')}", ""]

    hist_p = os.path.join(out, "train_history.csv")
    if os.path.exists(hist_p):
        h = pd.read_csv(hist_p)
        md += ["## Attribution training (per epoch)", "", _table(h.round(4)), ""]

    att_p = os.path.join(out, "attr_metrics.json")
    if os.path.exists(att_p):
        a = json.load(open(att_p))
        md += ["## Attribution vs physics prior (validation)", "",
               "| | AP | F1 | precision | recall |", "|---|---|---|---|---|",
               f"| network (thr {a['det_thresh']:.3f}, val-selected) | {a['net_ap']:.3f} | {a['net_f1']:.3f} | "
               f"{a['net_prec']:.3f} | {a['net_rec']:.3f} |",
               f"| network (thr 0.5) | | {a['net_f1_at_0p5']:.3f} | {a['net_prec_at_0p5']:.3f} | {a['net_rec_at_0p5']:.3f} |",
               f"| physics prior only | {a['prior_ap']:.3f} | {a['prior_f1']:.3f} | {a['prior_prec']:.3f} | "
               f"{a['prior_rec']:.3f} |",
               f"| chance (base rate) | {a['base_rate']:.3f} | | | |", "",
               f"Temperature T = {a['temperature']:.3f}, val NLL {a['val_nll_T1']:.4f} -> {a['val_nll']:.4f}; "
               f"strength MAE (active, s_scale units) {a['strength_mae']:.3f}", ""]
        rows += [dict(section="attr", key=k, value=v) for k, v in a.items()]

    dg_p = os.path.join(out, "diag_metrics.json")
    if os.path.exists(dg_p):
        g = json.load(open(dg_p))
        md += ["## Observability diagnosis (validation, re-collected)", "",
               f"Active sources seen by at least one delivered reading with SNR >= {g['snr_min']}: "
               f"{g['frac_active_observable']:.2f} (median SNR {g['median_snr_active']:.2f})", "",
               "| | AP network | AP prior | chance | F1 network | F1 prior |", "|---|---|---|---|---|---|",
               *[f"| {k} | {g[k]['net_ap']:.3f} | {g[k]['prior_ap']:.3f} | {g[k]['chance']:.3f} | "
                 f"{g[k]['net_f1']:.3f} | {g[k]['prior_f1']:.3f} |" for k in ("all", "observable_only")], ""]
        bt = os.path.join(out, "diag_by_t.csv")
        if os.path.exists(bt):
            md += ["By mission step t:", "", _table(pd.read_csv(bt).round(3)), ""]
        rows += [dict(section="diag", key=f"{k}_{kk}", value=v) for k in ("all", "observable_only")
                 for kk, v in g[k].items()]
        rows.append(dict(section="diag", key="frac_active_observable", value=g["frac_active_observable"]))

    for tag in ("comm", "nocomm"):
        r_p = os.path.join(out, f"returns_{tag}.csv")
        if os.path.exists(r_p):
            r = np.atleast_1d(np.loadtxt(r_p, delimiter=","))
            if r.ndim > 1:
                r = r[:, -1]
            q = max(1, len(r) // 10)
            first, last = float(np.mean(r[:q])), float(np.mean(r[-q:]))
            md += [f"## MAPPO ({tag})", "", f"{len(r)} logged points; mean return first 10 % {first:.4g}, "
                   f"last 10 % {last:.4g}, max {float(np.max(r)):.4g}", ""]
            rows += [dict(section=f"mappo_{tag}", key="return_first10pct", value=first),
                     dict(section=f"mappo_{tag}", key="return_last10pct", value=last)]

    ev_p = os.path.join(out, "summary.csv")
    if os.path.exists(ev_p):
        e = pd.read_csv(ev_p)
        md += ["## Evaluation on test scenarios (mean over scenarios; crb_eff median)", "",
               _table(e.round(4)), ""]
        for _, rr in e.iterrows():
            rows += [dict(section=f"eval_{rr['policy']}", key=k, value=rr[k]) for k in e.columns if k != "policy"]

    log_p = os.path.join(out, "log.txt")
    if os.path.exists(log_p):
        stages = [ln.strip() for ln in open(log_p) if "finished in" in ln]
        if stages:
            md += ["## Stage timings (latest runs)", "", *[f"- {s}" for s in stages[-10:]], ""]

    if len(md) <= 2:
        md.append("(no results yet)")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(md) + "\n")
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(out, "summary_all.csv"), index=False)
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/full")
