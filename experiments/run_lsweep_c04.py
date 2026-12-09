# -*- coding: utf-8 -*-
"""Add the C=0.4 column to the window-length sweep.

The crossing sits between 0.4 and 0.5, and that is exactly the cell Table S3
omits, so the column is added here rather than left out of the table.  Everything here is copied from
run_lsweep.py -- same generator, same seeds, same settings -- and only the
coupling list changes, so the new column is comparable with the existing six.

Writes a separate file; e1_lsweep.json is left untouched.
"""
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

import paths  # noqa: E402
paths.add_import_paths(here=_HERE)

from featlib import extract, variance_decomposition  # noqa: E402

OUT = paths.RESULTS
LOG = paths.log_path("e1_lsweep_c04.log")
os.makedirs(OUT, exist_ok=True)
_fh = open(LOG, "w", encoding="utf-8")


def log(m):
    _fh.write(str(m) + "\n")
    _fh.flush()


def metrics(pred, true):
    n = true.shape[0]
    off = ~np.eye(n, dtype=bool)
    p, t = pred[off].astype(int), true[off].astype(int)
    tp = int(((p == 1) & (t == 1)).sum()); fp = int(((p == 1) & (t == 0)).sum())
    fn = int(((p == 0) & (t == 1)).sum()); tn = int(((p == 0) & (t == 0)).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else float("nan")
    return f1, tnr


def feature_granger(F, max_lags=10, signif=0.05):
    """Target = lam_j, causes = (lam_i, a_i); joint Wald test, as in run_lsweep."""
    from statsmodels.tsa.api import VAR
    lam, a = F["lam"], F["a"]
    d = lam.shape[0]
    cm = np.zeros((d, d), dtype=int)
    for caused in range(d):
        for causing in range(d):
            if caused == causing:
                continue
            try:
                cols = np.column_stack([lam[caused], lam[causing], a[causing]])
                res = VAR(cols).fit(maxlags=max_lags)
                t = res.test_causality(caused=[0], causing=[1, 2], kind="wald",
                                       signif=signif)
                if float(t.pvalue) < signif:
                    cm[causing, caused] = 1
            except Exception:
                continue
    return cm


def main():
    from data.ou_process import ou_process
    from causal_discovery.granger import granger

    N, L, LAG, TAUC, PEDGE, POST = 5, 5000, 5, 5.0, 0.5, True
    C_L, SB = [0.4], [0.0, 1.0]
    L_L = [30, 50, 80, 120, 200, 300, 500]
    SEEDS = range(20)

    rows = []
    t0 = time.time()
    for C in C_L:
        for sb in SB:
            for seed in SEEDS:
                np.random.seed(10000 + seed)
                d = ou_process(n_vars=N, length=L, prob_edge=PEDGE, lag=LAG,
                               causal_strength=C, post_causality=POST,
                               σ_g=1.0, σ_b=sb, tau_c=TAUC, stationary=True)
                proc, truth = d["process"], d["causal_matrix"]
                f1_raw, tnr_raw = metrics(granger(proc, max_lags=10), truth)

                for l in L_L:
                    lam, a, se = [], [], []
                    for j in range(N):
                        r = extract(proc[j], l, 1, "rect")
                        lam.append(r["lam"]); a.append(r["a"]); se.append(r["se_lam"])
                    F = dict(lam=np.vstack(lam), a=np.vstack(a))
                    se_c = np.concatenate(se)
                    vd = variance_decomposition(F["lam"].ravel(), se_c)
                    D = float(np.sqrt(max(vd["snr"], 0.0) * (L / l)))
                    cm_f = feature_granger(F, 10)
                    f1_f, tnr_f = metrics(cm_f, truth)
                    rows.append(dict(C=C, sb=sb, seed=seed, l=l,
                                     n_win=int(F["lam"].shape[1]),
                                     f1_raw=f1_raw, f1_feat=f1_f, tnr_feat=tnr_f,
                                     snr=vd["snr"], D=D))
                log("C=%s sb=%s seed=%d done (%.0fs)" % (C, sb, seed, time.time() - t0))

    agg = {}
    for sb in SB:
        for l in L_L:
            s = [r for r in rows if r["sb"] == sb and r["l"] == l]
            m = {}
            for k in ("f1_raw", "f1_feat", "n_win", "snr", "D"):
                v = np.array([r[k] for r in s], dtype=float)
                m[k] = float(v.mean())
            m["delta"] = m["f1_feat"] - m["f1_raw"]
            agg["%s_%s_%s" % (C_L[0], sb, l)] = m
            log("C=%.1f sb=%.1f l=%3d f1_t=%.3f f1_s=%.3f delta=%+.3f n=%d"
                % (C_L[0], sb, l, m["f1_raw"], m["f1_feat"], m["delta"], len(s)))

    with open(os.path.join(OUT, "e1_lsweep_c04.json"), "w", encoding="utf-8") as f:
        json.dump(dict(rows=rows, agg=agg), f, indent=2, ensure_ascii=False)
    log("written -> 05_results/e1_lsweep_c04.json")


if __name__ == "__main__":
    main()
    _fh.close()
