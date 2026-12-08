"""Channel analysis: which part of the spectral descriptor carries the coupling.

The generator injects additively, x_j += C * x_i(t - tau). Such a perturbation
changes the power (the intercept ``a``) of the target's local spectrum and leaves
its scaling exponent (the slope ``lambda``) almost untouched. If that holds, then
a test that treats ``a`` as a nuisance and tests ``lambda`` alone is starved of
signal precisely where the coupling is weak.

Outputs
-------
(i)  separability d' between edge and non-edge pairs in each channel
(ii) F1 for four channel configurations: full spectral (P), slope only (L),
     intercept as target (A), joint slope+intercept (J)

Protocol: N=5, L=5000, lag 5, tau_c 5.0, prob_edge 0.5, post-hoc injection,
sigma_g 1.0, window 50, stride 1, 8 seeds per cell.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths  # noqa: E402

paths.add_import_paths(os.path.dirname(os.path.abspath(__file__)))

from featlib import extract  # noqa: E402

OUT = paths.RESULTS
LOG = paths.log_path("run_channel.log")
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


def separability(lam, a, truth):
    """d' = (mean_edge - mean_non) / pooled sd, on |correlation| within each channel."""
    d = truth.shape[0]
    out = {}
    for name, X in (("lam", lam), ("a", a)):
        C = np.corrcoef(X)
        e, n = [], []
        for i in range(d):
            for j in range(d):
                if i == j:
                    continue
                (e if truth[i, j] == 1 else n).append(abs(C[i, j]))
        e = np.array(e); n = np.array(n)
        sd = np.sqrt((e.var(ddof=1) + n.var(ddof=1)) / 2) if len(e) > 1 else np.nan
        out[name] = dict(mu_edge=float(e.mean()), mu_non=float(n.mean()),
                         dprime=float((e.mean() - n.mean()) / sd) if sd and sd > 0 else np.nan)
    return out


def granger_variant(F, variant, max_lags=10, signif=0.05):
    """variant: P = full spectral, L = slope only, A = intercept as target, J = joint."""
    from statsmodels.tsa.api import VAR
    lam, a = F["lam"], F["a"]
    d = lam.shape[0]
    cm = np.zeros((d, d), dtype=int)
    for caused in range(d):
        for causing in range(d):
            if caused == causing:
                continue
            try:
                if variant == "P":
                    cols = np.column_stack([lam[caused], lam[causing], a[causing]])
                    res = VAR(cols).fit(maxlags=max_lags)
                    p = float(res.test_causality([0], [1, 2], kind="wald").pvalue)
                elif variant == "L":
                    cols = np.column_stack([lam[caused], lam[causing]])
                    res = VAR(cols).fit(maxlags=max_lags)
                    p = float(res.test_causality([0], [1], kind="wald").pvalue)
                elif variant == "A":
                    cols = np.column_stack([a[caused], lam[causing], a[causing]])
                    res = VAR(cols).fit(maxlags=max_lags)
                    p = float(res.test_causality([0], [1, 2], kind="wald").pvalue)
                elif variant == "J":
                    cols = np.column_stack([lam[caused], a[caused],
                                            lam[causing], a[causing]])
                    res = VAR(cols).fit(maxlags=max_lags)
                    p = float(res.test_causality([0, 1], [2, 3], kind="wald").pvalue)
                else:
                    raise ValueError(variant)
                if p < signif:
                    cm[causing, caused] = 1
            except Exception:
                continue
    return cm


def main():
    from oup_det import ou_process_det
    from causal_discovery.granger import granger

    N, L, LAG, TAUC, PEDGE, POST, WIN = 5, 5000, 5, 5.0, 0.5, True, 50
    C_L = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
    SB = [0.0, 1.0]
    SEEDS = range(8)
    VARIANTS = ["P", "L", "A", "J"]

    rows = []
    t0 = time.time()
    for C in C_L:
        for sb in SB:
            for seed in SEEDS:
                np.random.seed(10000 + seed)
                d = ou_process_det(n_vars=N, length=L, prob_edge=PEDGE, lag=LAG,
                                   causal_strength=C, post_causality=POST,
                                   σ_g=1.0, σ_b=sb, tau_c=TAUC, stationary=True,
                                   rng_seed=10000 + seed)
                proc, truth = d["process"], d["causal_matrix"]
                f1_raw, tnr_raw = metrics(granger(proc, max_lags=10), truth)

                lam, a = [], []
                for j in range(N):
                    r = extract(proc[j], WIN, 1, "rect")
                    lam.append(r["lam"]); a.append(r["a"])
                F = dict(lam=np.vstack(lam), a=np.vstack(a))
                sep = separability(F["lam"], F["a"], truth)

                rec = dict(C=C, sb=sb, seed=seed, n_edges=int(truth.sum()),
                           f1_raw=f1_raw, tnr_raw=tnr_raw,
                           sep_lam=sep["lam"]["dprime"], sep_a=sep["a"]["dprime"],
                           mu_lam_e=sep["lam"]["mu_edge"], mu_lam_n=sep["lam"]["mu_non"],
                           mu_a_e=sep["a"]["mu_edge"], mu_a_n=sep["a"]["mu_non"])
                for v in VARIANTS:
                    f1, tnr = metrics(granger_variant(F, v), truth)
                    rec[f"f1_{v}"] = f1
                    rec[f"tnr_{v}"] = tnr
                rows.append(rec)
            log(f"C={C} sb={sb} done ({time.time() - t0:.0f}s)")

    log("\n=== summary (mean over 8 seeds) ===")
    log(f"{'C':>5} {'sb':>4} {'f1_raw':>7} | {'f1_P':>6} {'f1_L':>6} {'f1_A':>6} {'f1_J':>6} "
        f"| {'d_lam':>6} {'d_a':>6} | {'|r|lam_e':>8} {'|r|lam_n':>8} "
        f"{'|r|a_e':>7} {'|r|a_n':>7}")
    agg = {}
    for C in C_L:
        for sb in SB:
            s = [r for r in rows if r["C"] == C and r["sb"] == sb]
            m = {k: float(np.mean([r[k] for r in s])) for k in
                 ("f1_raw", "f1_P", "f1_L", "f1_A", "f1_J",
                  "sep_lam", "sep_a", "mu_lam_e", "mu_lam_n", "mu_a_e", "mu_a_n")}
            agg[f"C={C}_sb={sb}"] = m
            log(f"{C:>5} {sb:>4} {m['f1_raw']:>7.3f} | {m['f1_P']:>6.3f} {m['f1_L']:>6.3f} "
                f"{m['f1_A']:>6.3f} {m['f1_J']:>6.3f} | {m['sep_lam']:>6.3f} {m['sep_a']:>6.3f} "
                f"| {m['mu_lam_e']:>8.3f} {m['mu_lam_n']:>8.3f} "
                f"{m['mu_a_e']:>7.3f} {m['mu_a_n']:>7.3f}")

    with open(f"{OUT}/e3_channel.json", "w", encoding="utf-8") as f:
        json.dump(dict(rows=rows, agg=agg), f, indent=2, ensure_ascii=False)
    log(f"\nwritten -> {OUT}/e3_channel.json")


if __name__ == "__main__":
    main()
    _fh.close()
