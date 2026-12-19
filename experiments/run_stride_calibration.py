# -*- coding: utf-8 -*-
"""Stride experiment: does window overlap change the calibration of the tests?

The spectral branch (PLACy) tests a VAR fitted to the slope/intercept trajectories
of overlapping windows (l=50, s=1 -> 4951 windows per variable, neighbours share
49 of 50 samples).  The time-domain branch fits its VAR to the raw levels and uses
no windows.  Comment 3 of the third round asks how the dependence between
overlapping windows acts on the Wald statistics.  This script measures it: the
same calibration grid (C in {0, 0.2, 0.5}, sbb in {0, 1}, seeds 0..19) is re-run
with the spectral stride s in {1, 5, 10, 25, 50}, i.e. from 4951 windows down to
100 non-overlapping ones.  At C=0 every rejection is a false alarm, so the change
in the false-positive rate as the overlap is removed is the effect of the overlap
on the test level.  The time-domain branch does not see s; its column is recorded
once and is a fixed reference.

Also recorded, from the stride-1 feature trajectories at C=0: the lag-k
autocorrelation of the window slope series (mean over the five variables), the
AR(1)-implied design effect (1+rho1)/(1-rho1) and effective count
n_eff = n (1-rho1)/(1+rho1), so that the analytic effective count L/l = 100 can
be compared with a measured one.

Outputs
-------
results/e8_stride.jsonl    one line per (C, sb, seed), appended; restart-safe
results/e8_stride.json     aggregates + diagnostics after the run
logs/run_stride_calibration.log
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths  # noqa: E402

paths.add_import_paths(os.path.dirname(os.path.abspath(__file__)))

from pvals import granger_pvals, placy_pvals  # noqa: E402
from oup_det import ou_process_det  # noqa: E402
from analysis.fft_with_fit import fft_with_fit  # noqa: E402

OUT = paths.RESULTS
JSONL = os.path.join(OUT, "e8_stride.jsonl")
AGG = os.path.join(OUT, "e8_stride.json")
LOG = paths.log_path("run_stride_calibration.log")

ALPHAS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
STRIDES = [1, 5, 10, 25, 50]
C_LIST = [0.0, 0.2, 0.5]
SB = [0.0, 1.0]
N_SEEDS = 20

N, L, LAG, TAUC, PEDGE, POST, WIN, MAXLAG = 5, 5000, 5, 5.0, 0.5, True, 50, 10

_fh = open(LOG, "a", encoding="utf-8")


def log(m):
    _fh.write(str(m) + "\n")
    _fh.flush()


def auc_from_p(pm, truth, off):
    s = -np.log10(np.clip(pm[off], 1e-12, 1.0))
    y = truth[off].astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    order = np.argsort(-s)
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    tpr = tp / y.sum()
    fpr = fp / (len(y) - y.sum())
    return float(np.trapezoid(np.concatenate([[0], tpr]),
                              np.concatenate([[0], fpr])))


def autocorr_diag(data_freq, n, kmax=79, kbart=50):
    """Autocorrelation of the window slope series and implied design effect.

    rho_k is the lag-k autocorrelation, averaged over the n variables.
    de_ar1      (1+rho1)/(1-rho1), the AR(1) reading.
    de_bartlett 1 + 2 sum_{k<=kbart} (1 - k/(kbart+1)) rho_k, a HAC-style reading.
    de_pos      1 + 2 sum_{k<=k_pos} rho_k, truncated where rho_k first turns
                non-positive.
    n_eff = nw / de.
    """
    nw = data_freq.shape[1]
    lag_max = min(kmax, nw - 2)
    prof = np.zeros(lag_max)
    for i in range(n):
        x = np.asarray(data_freq[2 * i], dtype=float)
        x = x - x.mean()
        v = float(np.dot(x, x))
        if v <= 0:
            continue
        for k in range(1, lag_max + 1):
            prof[k - 1] += float(np.dot(x[k:], x[:-k]) / v)
    prof = prof / max(1, n)
    nonpos = np.where(prof <= 0)[0]
    k_pos = int(nonpos[0]) if len(nonpos) else lag_max
    de_pos = 1.0 + 2.0 * float(np.sum(prof[:k_pos]))
    w = 1.0 - np.arange(1, kbart + 1) / (kbart + 1.0)
    de_bart = 1.0 + 2.0 * float(np.sum(w * prof[:kbart]))
    de_ar1 = (1.0 + prof[0]) / max(1e-12, (1.0 - prof[0]))
    return dict(nw=int(nw), rho1=float(prof[0]), rho2=float(prof[1]), rho5=float(prof[4]),
                de_ar1=float(de_ar1), n_eff_ar1=float(nw / de_ar1),
                de_bartlett=float(de_bart), n_eff_bartlett=float(nw / de_bart),
                k_pos=int(k_pos), de_pos=float(de_pos), n_eff_pos=float(nw / de_pos),
                rho_profile=[float(v) for v in prof])


def load_done():
    done = set()
    if os.path.exists(JSONL):
        with open(JSONL, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                done.add((round(float(r["C"]), 6), round(float(r["sb"]), 6), int(r["seed"])))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="one seed only, print detail")
    args = ap.parse_args()

    done = load_done()
    off = ~np.eye(N, dtype=bool)
    n_off = int(off.sum())
    t_start = time.time()
    n_new = 0

    for C in C_LIST:
        for sb in SB:
            for seed in (range(1) if args.test else range(N_SEEDS)):
                key = (round(float(C), 6), round(float(sb), 6), int(seed))
                if key in done:
                    continue
                t0 = time.time()
                np.random.seed(10000 + seed)
                d = ou_process_det(n_vars=N, length=L, prob_edge=PEDGE, lag=LAG,
                                   causal_strength=C, post_causality=POST,
                                   σ_g=1.0, σ_b=sb, tau_c=TAUC, stationary=True,
                                   rng_seed=10000 + seed)
                proc, truth = d["process"], d["causal_matrix"]
                pm_g = granger_pvals(proc, MAXLAG)

                rec = dict(C=C, sb=sb, seed=seed, n_edges=int(truth.sum()))
                # time-domain branch: stride-free
                rec["auc_g"] = auc_from_p(pm_g, truth, off)
                for a in ALPHAS:
                    rec["g_det_%g" % a] = float(np.nansum(pm_g[off] < a) / n_off)

                # spectral branch at each stride
                for st in STRIDES:
                    pm_p = placy_pvals(proc, WIN, st, MAXLAG)
                    rec["p_auc_%d" % st] = auc_from_p(pm_p, truth, off)
                    for a in ALPHAS:
                        rec["p_det_%d_%g" % (st, a)] = float(
                            np.nansum(pm_p[off] < a) / n_off)

                # feature-level diagnostics at stride 1 (C=0 only, to keep cost down)
                if C == 0.0:
                    df = fft_with_fit(proc, window_length=WIN, stride=1)
                    rec["diag"] = autocorr_diag(df, N)

                rec["secs"] = round(time.time() - t0, 2)
                with open(JSONL, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                n_new += 1
                if args.test:
                    print(json.dumps({k: v for k, v in rec.items() if k != "diag"},
                                     indent=1)[:1500])
                    if "diag" in rec:
                        print("diag:", {k: v for k, v in rec["diag"].items()
                                        if k != "rho_profile"})
                else:
                    log("C=%.2f sb=%.0f seed=%02d  %.1fs  total new %d  elapsed %.0fs"
                        % (C, sb, seed, rec["secs"], n_new, time.time() - t_start))

    if args.test:
        return

    # ---------------- aggregate ----------------
    rows = []
    with open(JSONL, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    log("\nrows %d" % len(rows))

    def m(sel, k):
        v = [r[k] for r in sel if k in r]
        return float(np.mean(v)) if v else float("nan")

    agg = dict(rows=len(rows), alphas=ALPHAS, strides=STRIDES, C=C_LIST, sb=SB,
               n_seeds=N_SEEDS, c0={}, cpos={}, diag={})
    log("\n=== C=0: realized false-positive rate (all 20 ordered pairs, every pair null) ===")
    log("%4s %6s %8s %8s %8s %8s %8s %8s" % ("sb", "alpha", "Granger", "s=1", "s=5", "s=10", "s=25", "s=50"))
    for sb in SB:
        sel = [r for r in rows if r["C"] == 0.0 and r["sb"] == sb]
        for a in ALPHAS:
            g = m(sel, "g_det_%g" % a)
            ds = [m(sel, "p_det_%d_%g" % (st, a)) for st in STRIDES]
            agg["c0"]["%g|%g" % (sb, a)] = dict(granger=g, placy=dict(zip(map(str, STRIDES), ds)))
            log("%4.0f %6.3f %8.4f " % (sb, a, g) + " ".join("%8.4f" % v for v in ds))

    log("\n=== C>0: practical rates at alpha=0.05 per stride (FPR/TPR/AUC) ===")
    for C in C_LIST[1:]:
        for sb in SB:
            sel = [r for r in rows if r["C"] == C and r["sb"] == sb]
            log("C=%.1f sb=%.0f  Granger AUC %.3f" % (C, sb, m(sel, "auc_g")))
            for st in STRIDES:
                agg["cpos"]["%g|%g|%d" % (C, sb, st)] = dict(
                    auc=m(sel, "p_auc_%d" % st),
                    det005=m(sel, "p_det_%d_0.05" % st))
                log("   s=%2d  det@0.05 %.4f  AUC %.3f" % (st, m(sel, "p_det_%d_0.05" % st),
                                                           m(sel, "p_auc_%d" % st)))

    log("\n=== C=0: autocorrelation of the window slope series (stride 1), mean over 5 variables ===")
    for sb in SB:
        sel = [r for r in rows if r["C"] == 0.0 and r["sb"] == sb and "diag" in r]
        d1 = [r["diag"]["rho1"] for r in sel]
        d2 = [r["diag"]["rho2"] for r in sel]
        d5 = [r["diag"]["rho5"] for r in sel]
        de = [r["diag"]["de_ar1"] for r in sel]
        ne = [r["diag"]["n_eff_ar1"] for r in sel]
        deb = [r["diag"]["de_bartlett"] for r in sel]
        neb = [r["diag"]["n_eff_bartlett"] for r in sel]
        dep = [r["diag"]["de_pos"] for r in sel]
        nep = [r["diag"]["n_eff_pos"] for r in sel]
        kp = [r["diag"]["k_pos"] for r in sel]
        prof = np.mean([r["diag"]["rho_profile"] for r in sel], axis=0).tolist()
        agg["diag"]["%g" % sb] = dict(rho1=float(np.mean(d1)), rho2=float(np.mean(d2)),
                                      rho5=float(np.mean(d5)), de_ar1=float(np.mean(de)),
                                      n_eff_ar1=float(np.mean(ne)),
                                      de_bartlett=float(np.mean(deb)),
                                      n_eff_bartlett=float(np.mean(neb)),
                                      de_pos=float(np.mean(dep)), n_eff_pos=float(np.mean(nep)),
                                      k_pos=float(np.mean(kp)), rho_profile=prof, n=len(sel))
        log("sb=%.0f  rho1 %.3f rho2 %.3f rho5 %.3f | DE_ar1 %.2f n_eff %.0f | DE_bartlett %s n_eff %.0f | DE_pos %.1f (k=%0.f) n_eff %.0f | n=%d seeds"
            % (sb, np.mean(d1), np.mean(d2), np.mean(d5), np.mean(de), np.mean(ne),
               ("%.1f" % np.mean(deb)), np.mean(neb), np.mean(dep), np.mean(kp), np.mean(nep), len(sel)))

    agg["seconds"] = time.time() - t_start
    with open(AGG, "w", encoding="utf-8") as fh:
        json.dump(agg, fh, indent=1)
    log("\nwritten -> %s" % AGG)


if __name__ == "__main__":
    main()
    _fh.close()
