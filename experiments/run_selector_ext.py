# -*- coding: utf-8 -*-
"""E4 extension: replay the frozen gate on ten couplings it was not tuned on.

The 15/16 figure was an in-sample count: the rule det_S >= 1/N and det_T > det_S
was read off the same 16 cells it is scored on. This runs five couplings that do
not appear anywhere in the paper's grid -- 0.15, 0.35, 0.45, 0.7, 0.8 -- each in
both noise colours, so the count becomes an out-of-sample check.

Nothing is refitted. The threshold is 1/N with N = 5, fixed before the run.

Same generator, same seeds (0..11), same PLaCy and Granger entry points as
run_selector.py, so the cells are directly comparable.

Output: 05_results/e4_selector_ext.json, flushed per seed.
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

from gatelib import gate_stats  # noqa: E402
from oup_det import ou_process_det  # noqa: E402

OUT = paths.RESULTS
LOG = paths.log_path("e4_selector_ext.log")
_fh = open(LOG, "w", encoding="utf-8")


def log(m):
    _fh.write(str(m) + "\n")
    _fh.flush()


def metrics(pred, true):
    n = true.shape[0]
    off = ~np.eye(n, dtype=bool)
    p, t = pred[off].astype(int), true[off].astype(int)
    tp = int(((p == 1) & (t == 1)).sum()); fp = int(((p == 1) & (t == 0)).sum())
    fn = int(((p == 0) & (t == 1)).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return dict(f1=f1, det=(tp + fp) / (n * (n - 1)))


def rule(det_s, det_t, N):
    """frozen in analyze_selector.py before this run; not refitted here."""
    return det_s >= 1.0 / N and det_t > det_s


def main():
    from causal_discovery.granger import granger
    from causal_discovery.placy import PLACy

    N, L, LAG, TAUC, PEDGE, POST, WIN = 5, 5000, 5, 5.0, 0.5, True, 50
    C_NEW = [0.15, 0.35, 0.45, 0.7, 0.8]
    SB = [0.0, 1.0]
    SEEDS = range(12)

    rows = []
    fh = open(os.path.join(OUT, "e4_rows_ext.jsonl"), "w", encoding="utf-8")
    t0 = time.time()
    for C in C_NEW:
        for sb in SB:
            for seed in SEEDS:
                np.random.seed(10000 + seed)
                d = ou_process_det(n_vars=N, length=L, prob_edge=PEDGE, lag=LAG,
                                   causal_strength=C, post_causality=POST,
                                   σ_g=1.0, σ_b=sb, tau_c=TAUC, stationary=True,
                                   rng_seed=10000 + seed)
                proc, truth = d["process"], d["causal_matrix"]
                m_raw = metrics(granger(proc, max_lags=10), truth)
                m_P = metrics(PLACy(proc, max_lags=10, window_length=WIN,
                                    stride=1), truth)
                g = gate_stats(proc, 10)
                rec = dict(C=C, sb=sb, seed=seed, n_edges=int(truth.sum()),
                           f1_raw=m_raw["f1"], f1_P=m_P["f1"],
                           det_raw=m_raw["det"], det_P=m_P["det"],
                           g_corr=g["g"],
                           pick_s=bool(rule(m_P["det"], m_raw["det"], N)))
                rows.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            log(f"C={C} sb={sb} done ({time.time() - t0:.0f}s)")

    log(f"\n=== unseen couplings, frozen rule (1/N = {1.0 / N:.2f}) ===")
    log(f"{'C':>5} {'sb':>4} {'det_T':>7} {'det_S':>7} {'F1_T':>7} {'F1_S':>7} "
        f"{'pick':>5} {'better':>6} {'cell':>5} {'seeds ok':>9}")
    cells = []
    for C in C_NEW:
        for sb in SB:
            s = [r for r in rows if r["C"] == C and r["sb"] == sb]
            det_t = float(np.mean([r["det_raw"] for r in s]))
            det_s = float(np.mean([r["det_P"] for r in s]))
            f1_t = float(np.mean([r["f1_raw"] for r in s]))
            f1_s = float(np.mean([r["f1_P"] for r in s]))
            pick = "S" if rule(det_s, det_t, N) else "T"
            better = "S" if f1_s > f1_t else "T"
            # per-seed agreement, using the same frozen rule
            ok_seeds = sum(1 for r in s
                           if ("S" if r["pick_s"] else "T")
                           == ("S" if r["f1_P"] > r["f1_raw"] else "T"))
            cells.append(dict(C=C, sb=sb, det_t=det_t, det_s=det_s,
                              f1_t=f1_t, f1_s=f1_s, pick=pick, better=better,
                              cell_ok=(pick == better), seed_ok=ok_seeds,
                              n=len(s)))
            log(f"{C:>5} {sb:>4} {det_t:>7.3f} {det_s:>7.3f} {f1_t:>7.3f} "
                f"{f1_s:>7.3f} {pick:>5} {better:>6} "
                f"{'OK' if pick == better else 'MISS':>5} {ok_seeds:>5}/{len(s)}")

    n_cell_ok = sum(1 for c in cells if c["cell_ok"])
    n_seed = sum(c["n"] for c in cells)
    n_seed_ok = sum(c["seed_ok"] for c in cells)
    log(f"\ncell-level: {n_cell_ok}/{len(cells)} correct")
    log(f"seed-level: {n_seed_ok}/{n_seed} correct")
    from scipy.stats import binomtest
    p_val = binomtest(n_cell_ok, len(cells), 0.5, alternative="greater").pvalue
    log(f"one-sided binomial p (>{len(cells)//2} of {len(cells)}) = {p_val:.2e}")

    with open(os.path.join(OUT, "e4_selector_ext.json"), "w", encoding="utf-8") as f:
        json.dump(dict(rows=rows, cells=cells, C_new=C_NEW, seeds=12,
                       cell_ok=n_cell_ok, n_cells=len(cells),
                       seed_ok=n_seed_ok, n_seeds=n_seed,
                       p_binom=p_val), f, indent=2, ensure_ascii=False)
    log("\nwritten -> 05_results/e4_selector_ext.json")


if __name__ == "__main__":
    main()
    _fh.close()
