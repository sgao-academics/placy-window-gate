"""Calibration: nominal significance against realized false-positive rate.

Why this is necessary
---------------------
Both branches test N(N-1) ordered pairs with a Wald test and call an edge when
p < 0.05. If the p-values are not calibrated, "higher F1" may mean nothing more
than "looser threshold". The reference paper reports no false-positive curve.

Two denominators, and why both are recorded
-------------------------------------------
Setting the coupling strength to zero does not empty the truth matrix: the
generator still marks 3-7 edges and only sets their strength to zero, so the data
carry no effect anywhere. Two denominators follow.

  det_*   rejections over all N(N-1) = 20 ordered pairs. With no effect anywhere,
          this is the type-I error rate and it does not depend on how the truth
          matrix happens to be marked. This is the quantity plotted in
          Fig. 2(a) of the paper and quoted in its text.
  fpr_*   rejections over the non-edge pairs alone. Lower, because rejections
          landing on a marked but effect-free pair are excluded from the
          numerator. Recorded for readers who prefer a non-edge denominator over
          the true non-edges of this particular truth draw.

At C=0 the two differ by about 0.14 at alpha=0.001 (0.468 against 0.328 for the
time-domain branch under colored noise).

For C>0 the practical rates use the truth matrix: FP / true non-edges and
TP / true edges. AUC is reported as well, so that the two branches can be
compared on discrimination even when their p-value scales differ.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths  # noqa: E402

paths.add_import_paths(os.path.dirname(os.path.abspath(__file__)))

from pvals import granger_pvals, placy_pvals  # noqa: E402

OUT = paths.RESULTS
LOG = paths.log_path("run_fpr.log")
_fh = open(LOG, "w", encoding="utf-8")


def log(m):
    _fh.write(str(m) + "\n")
    _fh.flush()


ALPHAS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]


def auc_from_p(pm, truth, off):
    """AUC using the p-value as a score (smaller = more edge-like)."""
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


def main():
    # oup_det = the reference generator with the colored component seeded; see its
    # docstring.  At sigma_b = 0 the two are bit-identical.
    from oup_det import ou_process_det

    N, L, LAG, TAUC, PEDGE, POST, WIN = 5, 5000, 5, 5.0, 0.5, True, 50
    C_L = [0.0, 0.2, 0.5]
    SB = [0.0, 1.0]
    SEEDS = range(20)
    off = ~np.eye(N, dtype=bool)
    n_off = int(off.sum())

    rows = []
    for C in C_L:
        for sb in SB:
            for seed in SEEDS:
                np.random.seed(10000 + seed)
                d = ou_process_det(n_vars=N, length=L, prob_edge=PEDGE, lag=LAG,
                                   causal_strength=C, post_causality=POST,
                                   σ_g=1.0, σ_b=sb, tau_c=TAUC, stationary=True,
                                   rng_seed=10000 + seed)
                proc, truth = d["process"], d["causal_matrix"]
                pm_g = granger_pvals(proc, 10)
                pm_p = placy_pvals(proc, WIN, 1, 10)
                rec = dict(C=C, sb=sb, seed=seed,
                           n_edges=int(truth.sum()),
                           auc_g=auc_from_p(pm_g, truth, off),
                           auc_p=auc_from_p(pm_p, truth, off))
                for a in ALPHAS:
                    det_g = int(np.nansum(pm_g[off] < a))
                    det_p = int(np.nansum(pm_p[off] < a))
                    rec[f"det_g_{a}"] = det_g / n_off
                    rec[f"det_p_{a}"] = det_p / n_off
                    # non-edge denominator: off-diagonal cells only (the diagonal
                    # is neither an edge nor a non-edge)
                    ag = np.where(np.isnan(pm_g), 1.0, pm_g) < a
                    ap = np.where(np.isnan(pm_p), 1.0, pm_p) < a
                    t = truth.astype(bool)
                    nonedge = off & ~t
                    rec[f"fpr_g_{a}"] = float((ag & nonedge).sum() / nonedge.sum())
                    rec[f"tpr_g_{a}"] = float((ag & t).sum() / t.sum())
                    rec[f"fpr_p_{a}"] = float((ap & nonedge).sum() / nonedge.sum())
                    rec[f"tpr_p_{a}"] = float((ap & t).sum() / t.sum())
                rows.append(rec)
            log(f"C={C} sb={sb} done ({len(rows)}/{len(C_L) * len(SB) * len(SEEDS)})")

    # ---------------- summary ----------------
    log("\n=== C=0, coupling off: det(alpha) over all ordered pairs (should track alpha) ===")
    log(f"{'sb':>4} {'alpha':>7} {'Granger':>9} {'PLaCy':>9} {'ratioG':>7} {'ratioP':>7}")
    det = {}
    for sb in SB:
        s = [r for r in rows if r["C"] == 0.0 and r["sb"] == sb]
        for a in ALPHAS:
            g = float(np.mean([r[f"det_g_{a}"] for r in s]))
            p = float(np.mean([r[f"det_p_{a}"] for r in s]))
            det[f"sb={sb}_a={a}"] = dict(granger=g, placy=p)
            log(f"{sb:>4} {a:>7.3f} {g:>9.4f} {p:>9.4f} {g / a:>7.1f} {p / a:>7.1f}")

    log("\n=== C>0, practical rates: FPR / TPR / AUC ===")
    log(f"{'C':>4} {'sb':>4} {'alpha':>6} {'G:FPR':>7} {'G:TPR':>7} {'P:FPR':>7} "
        f"{'P:TPR':>7} {'AUC_G':>7} {'AUC_P':>7}")
    for C in C_L:
        for sb in SB:
            s = [r for r in rows if r["C"] == C and r["sb"] == sb]
            auc_g = float(np.nanmean([r["auc_g"] for r in s]))
            auc_p = float(np.nanmean([r["auc_p"] for r in s]))
            for a in (0.01, 0.05, 0.1):
                fg = float(np.mean([r[f"fpr_g_{a}"] for r in s]))
                tg = float(np.mean([r[f"tpr_g_{a}"] for r in s]))
                fp_ = float(np.mean([r[f"fpr_p_{a}"] for r in s]))
                tp_ = float(np.mean([r[f"tpr_p_{a}"] for r in s]))
                log(f"{C:>4} {sb:>4} {a:>6.2f} {fg:>7.3f} {tg:>7.3f} {fp_:>7.3f} "
                    f"{tp_:>7.3f} {auc_g:>7.3f} {auc_p:>7.3f}")

    with open(f"{OUT}/e5_fpr.json", "w", encoding="utf-8") as f:
        json.dump(dict(rows=rows, alphas=ALPHAS, det=det), f,
                  indent=2, ensure_ascii=False)
    log(f"\nwritten -> {OUT}/e5_fpr.json")


if __name__ == "__main__":
    main()
    _fh.close()
