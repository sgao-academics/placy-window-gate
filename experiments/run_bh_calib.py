"""Benjamini-Hochberg control on the calibration harness (supplement S4).

Sec. V of the paper quotes per-test levels and notes that the calibration grid of
S4 is per-test too.  S11 already applies BH to the phase diagram; this driver
applies the same step-up at q = alpha to the calibration grid: the 6 cells
(C in {0, 0.2, 0.5} x sigma_b in {0, 1}), 20 seeds each, N(N-1) = 20 tests per
seed and branch.  What is asked is whether the 305x inflation at C = 0 under
colored noise survives a multiplicity correction, and what the true-negative rate
at alpha = 0.05 looks like under BH.

For every seed the p-value matrices are recomputed with ``pvals.py`` (the
re-expression that reproduces the released adjacency at alpha = 0.05, S4/S9) and
scored twice: per-test at alpha, and BH at q = alpha.

Output: ``results/e12_bh_calib.json`` (rows, summary), ``logs/run_bh_calib.log``.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths  # noqa: E402

paths.add_import_paths(os.path.dirname(os.path.abspath(__file__)))

from pvals import granger_pvals, placy_pvals  # noqa: E402

N, L, LAG, TAUC, PEDGE, POST, WIN = 5, 5000, 5, 5.0, 0.5, True, 50
C_L = [0.0, 0.2, 0.5]
SB = [0.0, 1.0]
SEEDS = range(20)
ALPHAS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]


def bh_adj(pm, q):
    """Benjamini-Hochberg step-up at level q on the finite entries of pm."""
    flat = pm[~np.isnan(pm)]
    m = flat.size
    adj = np.zeros(pm.shape, dtype=int)
    if m == 0:
        return adj
    ps = np.sort(flat)
    thr = q * np.arange(1, m + 1) / m
    ok = ps <= thr
    if not ok.any():
        return adj
    pcut = ps[np.nonzero(ok)[0].max()]
    return ((pm <= pcut) & ~np.isnan(pm)).astype(int)


def scores(pred, truth, off):
    p, t = pred[off].astype(int), truth[off].astype(int)
    tp = int(((p == 1) & (t == 1)).sum()); fp = int(((p == 1) & (t == 0)).sum())
    fn = int(((p == 0) & (t == 1)).sum()); tn = int(((p == 0) & (t == 0)).sum())
    nonedge = off & ~truth.astype(bool)
    return dict(det=(tp + fp) / int(off.sum()),
                tnr=(tn / (tn + fp)) if (tn + fp) else float("nan"),
                tpr=(tp / (tp + fn)) if (tp + fn) else float("nan"),
                fpr=float((pred[nonedge] == 1).sum() / nonedge.sum()))


def run_one(job):
    from oup_det import ou_process_det

    C, sb, seed = job
    np.random.seed(10000 + seed)
    d = ou_process_det(n_vars=N, length=L, prob_edge=PEDGE, lag=LAG,
                       causal_strength=C, post_causality=POST, σ_g=1.0, σ_b=sb,
                       tau_c=TAUC, stationary=True, rng_seed=10000 + seed)
    proc, truth = d["process"], d["causal_matrix"]
    off = ~np.eye(N, dtype=bool)
    rec = dict(C=C, sb=sb, seed=seed, n_edges=int(truth.sum()))
    for br, pm in (("t", granger_pvals(proc, 10)),
                   ("s", placy_pvals(proc, WIN, 1, 10))):
        valid = ~np.isnan(pm)
        rec[f"n_valid_{br}"] = int(valid.sum())
        for a in ALPHAS:
            a_t = (np.where(np.isnan(pm), 1.0, pm) < a).astype(int)
            a_b = bh_adj(pm, a)
            for tag, adj in (("pt", a_t), ("bh", a_b)):
                s = scores(adj, truth, off)
                rec[f"det_{br}_{tag}_{a}"] = s["det"]
                rec[f"tnr_{br}_{tag}_{a}"] = s["tnr"]
                rec[f"tpr_{br}_{tag}_{a}"] = s["tpr"]
                rec[f"fpr_{br}_{tag}_{a}"] = s["fpr"]
                rec[f"nrej_{br}_{tag}_{a}"] = int(adj.sum())
    return rec


def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed

    jobs = [(C, sb, s) for C in C_L for sb in SB for s in SEEDS]
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if k % 20 == 0:
                print(f"{k}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)

    out = dict(configuration=dict(N=N, L=L, C=C_L, sb=SB, seeds=len(SEEDS),
                                  alphas=ALPHAS, bh_q="same alpha grid"),
               rows=rows)
    with open(os.path.join(paths.RESULTS, "e12_bh_calib.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=1)

    # ---- console summary ----
    def mean(C, sb, br, tag, key, a):
        ss = [r for r in rows if r["C"] == C and r["sb"] == sb]
        return float(np.mean([r[f"{key}_{br}_{tag}_{a}"] for r in ss]))

    print("\n=== C=0, rejection rate over all 20 ordered pairs (det) ===")
    print(f"{'sb':>4} {'alpha':>7} | {'per-test T':>10} {'BH T':>8} | "
          f"{'per-test S':>10} {'BH S':>8}")
    for sb in SB:
        for a in ALPHAS:
            print(f"{sb:>4} {a:>7.3f} | {mean(0.0, sb, 't', 'pt', 'det', a):>10.4f} "
                  f"{mean(0.0, sb, 't', 'bh', 'det', a):>8.4f} | "
                  f"{mean(0.0, sb, 's', 'pt', 'det', a):>10.4f} "
                  f"{mean(0.0, sb, 's', 'bh', 'det', a):>8.4f}")

    print("\n=== TNR at alpha = 0.05, per-test vs BH (both C = 0 and C > 0) ===")
    print(f"{'C':>4} {'sb':>4} | {'T pt':>6} {'T bh':>6} | {'S pt':>6} {'S bh':>6}")
    for C in C_L:
        for sb in SB:
            print(f"{C:>4} {sb:>4} | {mean(C, sb, 't', 'pt', 'tnr', 0.05):>6.3f} "
                  f"{mean(C, sb, 't', 'bh', 'tnr', 0.05):>6.3f} | "
                  f"{mean(C, sb, 's', 'pt', 'tnr', 0.05):>6.3f} "
                  f"{mean(C, sb, 's', 'bh', 'tnr', 0.05):>6.3f}")

    print("\nwritten -> results/e12_bh_calib.json")


if __name__ == "__main__":
    main()
