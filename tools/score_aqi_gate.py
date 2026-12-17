# -*- coding: utf-8 -*-
"""Replay the 1/N gate on the AQI-36 windows (supplement S7).

S7 reports that the two branches swap places in F1 between reference densities
0.08 and 0.46 while their specificity signature does not move.  This script asks
what the gate of Sec. VI does on the same 17 windows and the same reference graphs
(k = 1..12, density 0.04..0.50): per window it reads the two detection rates,
applies the frozen rule (spectral iff det_S >= 1/N and det_T > det_S, N = 36,
1/N = 0.0278) and also checks the aggregate form of the same rule.

No new run: it scores the p-value matrices already in results/aqi/<config>/mats/.

Output: results/aqi/gate_replay.json, printed table.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.environ.get("PLACY_UPSTREAM",
                                  os.path.join(ROOT, "third_party", "placy", "src")))
sys.path.insert(0, os.path.join(ROOT, "experiments", "aqi"))

import aqi_pvals as pvals  # noqa: E402

DATA = os.environ.get("AQI_DATA", os.path.join(ROOT, "data", "aqi", "built"))
CKPT_ROOT = os.environ.get("AQI_RESULTS", os.path.join(ROOT, "results", "aqi"))
KS = tuple(range(1, 13))
ALPHA = 0.05
CONFIGS = ("std",)


def knn_graph(dist, k):
    n = dist.shape[0]
    A = np.zeros((n, n), dtype=float)
    for i in range(n):
        order = np.argsort(dist[i])
        A[i, [j for j in order if j != i][:k]] = 1.0
    A = ((A + A.T) > 0).astype(float)
    np.fill_diagonal(A, 0.0)
    return A


def metrics(pred, true):
    n = true.shape[0]
    off = ~np.eye(n, dtype=bool)
    p, t = pred[off].astype(int), true[off].astype(int)
    tp = int(((p == 1) & (t == 1)).sum()); fp = int(((p == 1) & (t == 0)).sum())
    fn = int(((p == 0) & (t == 1)).sum()); tn = int(((p == 0) & (t == 0)).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return dict(f1=f1, det=(tp + fp) / (n * (n - 1)),
                tnr=(tn / (tn + fp)) if (tn + fp) else float("nan"))


def load(d, n_win):
    out = {"granger": [], "placy": []}
    for br in out:
        for i in range(n_win):
            out[br].append(np.load(os.path.join(d, "mats", f"win{i:02d}_{br}.npy")))
    return out


def main():
    dist = np.load(os.path.join(DATA, "aqi_dist.npy"))
    n = dist.shape[0]
    graphs = {k: knn_graph(dist, k) for k in KS}
    dens = {k: graphs[k].sum() / (n * (n - 1)) for k in KS}
    thr = 1.0 / n

    res = {}
    for name in CONFIGS:
        d = os.path.join(CKPT_ROOT, name)
        if not os.path.isdir(os.path.join(d, "mats")):
            print("missing mats for", name)
            continue
        nwin = len([f for f in os.listdir(os.path.join(d, "mats"))
                    if f.endswith("_placy.npy")])
        mats = load(d, nwin)
        print(f"=== {name}: {nwin} windows, N = {n}, 1/N = {thr:.4f} ===")
        hdr = (f"{'k':>2} {'dens':>6} | {'F1_T':>6} {'F1_S':>6} {'dF1':>6} {'wins S':>6} | "
               f"{'det_T':>6} {'det_S':>6} {'pre':>4} | {'gate_win':>8} {'gate_agg':>8} "
               f"{'agg pick':>8} | {'right/win':>9}")
        print(hdr)
        rows = []
        for k in KS:
            tr = graphs[k]
            mt = [metrics(pvals.threshold(pv, ALPHA), tr) for pv in mats["granger"]]
            ms = [metrics(pvals.threshold(pv, ALPHA), tr) for pv in mats["placy"]]
            f1t = np.array([m["f1"] for m in mt]); f1s = np.array([m["f1"] for m in ms])
            det_t = np.array([m["det"] for m in mt]); det_s = np.array([m["det"] for m in ms])
            use = (det_s >= thr) & (det_t > det_s)
            sel = np.where(use, f1s, f1t)
            right = int(((use & (f1s > f1t)) | (~use & (f1t >= f1s))).sum())
            npos = int((f1s - f1t > 1e-12).sum())
            agg_use = bool(det_s.mean() >= thr and det_t.mean() > det_s.mean())
            agg_pick = "S" if agg_use else "T"
            agg_right = bool(agg_use == (f1s.mean() > f1t.mean()))
            npre = int((det_s >= thr).sum())
            rows.append(dict(k=k, density=float(dens[k]), f1_t=float(f1t.mean()),
                             f1_s=float(f1s.mean()),
                             det_t=float(det_t.mean()), det_s=float(det_s.mean()),
                             spec_windows=npos, use_s_windows=int(use.sum()),
                             pre_condition_windows=npre,
                             gate_window_f1=float(sel.mean()),
                             gate_window_right=right,
                             gate_agg_pick=agg_pick, gate_agg_right=agg_right,
                             always_time_f1=float(f1t.mean()),
                             always_spec_f1=float(f1s.mean())))
            print(f"{k:>2} {dens[k]:>6.3f} | {f1t.mean():>6.3f} {f1s.mean():>6.3f} "
                  f"{(f1s.mean() - f1t.mean()):>+6.3f} {npos:>3}/{nwin:<2} | "
                  f"{det_t.mean():>6.3f} {det_s.mean():>6.3f} {npre:>4} | "
                  f"{sel.mean():>8.3f} {sel.mean():>8.3f} {agg_pick:>8} | {right:>3}/{nwin:<2}"
                  f"{'' if agg_right else '  (agg wrong)'}")
        res[name] = rows

    out = os.path.join(CKPT_ROOT, "gate_replay.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(dict(configs=res, alpha=ALPHA, N=n, prior=thr), f, indent=2)
    print("\nwritten ->", out)


if __name__ == "__main__":
    main()
