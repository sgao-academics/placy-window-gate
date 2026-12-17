"""Multiplicity: the same phase diagram and gate under Benjamini-Hochberg control.

The paper reports per-test levels: each branch decides on N(N-1) ordered pairs at a
nominal alpha, and Sec. V states that Benjamini-Hochberg (BH) is the standard device
for converting a per-test level into an edge-level guarantee.  This driver runs the
other direction: it applies BH at q = 0.05 to the p-values of each branch (one series,
one seed, m = 20 valid tests) and asks whether the boundary, the branch ranking and
the gate survive the correction.

Inputs
------
The same 16 cells x 12 seeds as Table I (run_selector.py), regenerated with the
p-value re-expression of ``pvals.py``.  At alpha = 0.05 the p-value re-expression
reproduces the released adjacency element-wise (``run_equiv.py``: 24/24 series per
branch); the row records carry both the per-test and the BH adjacency so the two
criteria are computed from the same series, seed by seed.

Output: ``results/e9_bh.json`` (rows, per-cell summary, crossing, gate replay) and
``logs/run_bh.log``.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths  # noqa: E402

paths.add_import_paths(os.path.dirname(os.path.abspath(__file__)))

from pvals import granger_pvals, placy_pvals, to_adj  # noqa: E402

OUT = paths.RESULTS
LOG = paths.log_path("run_bh.log")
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
    return dict(f1=f1, tp=tp, fp=fp, fn=fn, tn=tn)


def bh_adj(pm, q=0.05):
    """Benjamini-Hochberg step-up at level q on the finite entries of ``pm``.

    m = number of finite p-values (20 here).  Largest k with p_(k) <= q k / m;
    reject every hypothesis with p <= p_(k).  None rejected if no k qualifies.
    """
    flat = pm[~np.isnan(pm)]
    m = flat.size
    adj = np.zeros(pm.shape, dtype=int)
    if m == 0:
        return adj, 0
    ps = np.sort(flat)
    thr = q * np.arange(1, m + 1) / m
    ok = ps <= thr
    if not ok.any():
        return adj, 0
    pcut = ps[np.nonzero(ok)[0].max()]
    adj = ((pm <= pcut) & ~np.isnan(pm)).astype(int)
    return adj, int(adj.sum())


def zero_crossing(xs, ys):
    for i in range(len(xs) - 1):
        if ys[i] < 0 <= ys[i + 1]:
            x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
            return x0 + (0 - y0) * (x1 - x0) / (y1 - y0) if y1 != y0 else x0
    return float("nan")


def rule(det_s, det_t, N):
    return det_s >= 1.0 / N and det_t > det_s


def summaries(rows, suffix, N=5):
    """Per-cell means and the pooled Table-II style summary for one criterion."""
    cells = {}
    for r in rows:
        cells.setdefault((r["C"], r["sb"]), []).append(r)
    Cs = sorted({r["C"] for r in rows})
    SBs = sorted({r["sb"] for r in rows})
    cell_out = []
    picks = []
    for C in Cs:
        for sb in SBs:
            s = cells[(C, sb)]
            f_t = np.array([r["f1_t" + suffix] for r in s])
            f_s = np.array([r["f1_s" + suffix] for r in s])
            d_t = float(np.mean([r["det_t" + suffix] for r in s]))
            d_s = float(np.mean([r["det_s" + suffix] for r in s]))
            use_s = rule(d_s, d_t, N)
            f_sel = f_s if use_s else f_t
            f_or = np.maximum(f_t, f_s)
            cell_out.append(dict(C=C, sb=sb, f1_t=float(f_t.mean()), f1_s=float(f_s.mean()),
                                 det_t=d_t, det_s=d_s, use_s=bool(use_s)))
            picks.append((use_s, f_t, f_s, f_sel, f_or))
    all_t = np.concatenate([p[1] for p in picks])
    all_s = np.concatenate([p[2] for p in picks])
    all_sel = np.concatenate([p[3] for p in picks])
    all_or = np.concatenate([p[4] for p in picks])
    ok = sum(1 for (use_s, f_t, f_s, *_) in picks
             if bool(use_s) == bool(f_s.mean() > f_t.mean()))
    return dict(cells=cell_out,
                summary=dict(always_time=float(all_t.mean()),
                             always_spectral=float(all_s.mean()),
                             selector=float(all_sel.mean()),
                             oracle=float(all_or.mean()),
                             gate_cells_right=int(ok)))


def main():
    from oup_det import ou_process_det

    N, L, LAG, TAUC, PEDGE, POST, WIN = 5, 5000, 5, 5.0, 0.5, True, 50
    C_L = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0]
    SB = [0.0, 1.0]
    SEEDS = range(12)
    N_OFF = N * (N - 1)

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

                pm_t = granger_pvals(proc, 10)
                pm_s = placy_pvals(proc, WIN, 1, 10)

                a_t = to_adj(pm_t, 0.05); a_s = to_adj(pm_s, 0.05)
                b_t, nt_bh = bh_adj(pm_t, 0.05)
                b_s, ns_bh = bh_adj(pm_s, 0.05)

                mt, ms = metrics(a_t, truth), metrics(a_s, truth)
                mb_t, mb_s = metrics(b_t, truth), metrics(b_s, truth)

                rows.append(dict(
                    C=C, sb=sb, seed=seed, n_edges=int(truth.sum()),
                    f1_t=mt["f1"], f1_s=ms["f1"],
                    det_t=(mt["tp"] + mt["fp"]) / N_OFF,
                    det_s=(ms["tp"] + ms["fp"]) / N_OFF,
                    f1_t_bh=mb_t["f1"], f1_s_bh=mb_s["f1"],
                    det_t_bh=(mb_t["tp"] + mb_t["fp"]) / N_OFF,
                    det_s_bh=(mb_s["tp"] + mb_s["fp"]) / N_OFF,
                    nrej_t_bh=nt_bh, nrej_s_bh=ns_bh,
                ))
            log(f"C={C} sb={sb} done ({time.time() - t0:.0f}s)")

    summ = {"per_test": summaries(rows, ""), "bh": summaries(rows, "_bh")}

    # crossing of mean DeltaF1(C) for both criteria, both noise colours
    Cs = sorted({r["C"] for r in rows})
    cross = {}
    for crit, suf in (("per_test", ""), ("bh", "_bh")):
        for sb in SB:
            ys = []
            for C in Cs:
                s = [r for r in rows if r["C"] == C and r["sb"] == sb]
                ys.append(float(np.mean([r["f1_s" + suf] - r["f1_t" + suf] for r in s])))
            cross[f"{crit}_sb{sb}"] = zero_crossing(Cs, ys)

    # agreement of the two criteria, seed by seed on the decision-relevant quantities
    d_t_change = sum(1 for r in rows if (r["det_t"] > r["det_s"]) != (r["det_t_bh"] > r["det_s_bh"]))
    log("\n=== per-cell (mean over 12 seeds), per-test alpha=0.05 vs BH q=0.05 ===")
    log(f"{'C':>5} {'sb':>4} | {'F1_T':>6} {'F1_S':>6} {'det_T':>6} {'det_S':>6} | "
        f"{'F1_Tbh':>7} {'F1_Sbh':>7} {'detTbh':>7} {'detSbh':>7}")
    for c, b in zip(summ["per_test"]["cells"], summ["bh"]["cells"]):
        log(f"{c['C']:>5} {c['sb']:>4} | {c['f1_t']:>6.3f} {c['f1_s']:>6.3f} "
            f"{c['det_t']:>6.3f} {c['det_s']:>6.3f} | {b['f1_t']:>7.3f} {b['f1_s']:>7.3f} "
            f"{b['det_t']:>7.3f} {b['det_s']:>7.3f}")
    log("\n=== pooled summary ===")
    for crit in ("per_test", "bh"):
        s = summ[crit]["summary"]
        log(f"{crit:>9}: always_time {s['always_time']:.4f} | always_spectral "
            f"{s['always_spectral']:.4f} | selector {s['selector']:.4f} | "
            f"oracle {s['oracle']:.4f} | gate right {s['gate_cells_right']}/16")
    log("\n=== crossing ===")
    for k, v in cross.items():
        log(f"{k}: {v:.4f}")
    log(f"\nrows where the T>S ordering of det changes under BH: {d_t_change}")

    out = dict(
        configuration=dict(N=N, L=L, C=C_L, sb=SB, seeds=len(SEEDS),
                           prob_edge=PEDGE, lag=LAG, tau_c=TAUC, window=WIN,
                           stride=1, max_lags=10, alpha=0.05, bh_q=0.05),
        n_rows=len(rows),
        rows=rows,
        summary=summ,
        crossing=cross,
        det_order_changes=int(d_t_change),
    )
    with open(os.path.join(OUT, "e9_bh.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    log("written -> results/e9_bh.json")


if __name__ == "__main__":
    main()
    _fh.close()
