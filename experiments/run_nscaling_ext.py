# -*- coding: utf-8 -*-
"""E7 extension: N=10 gate check with 12 seeds per cell (was 2).

The two-seed version left the only miss sitting exactly on the threshold
(det_S = 0.1000 against 1/N = 0.1), so the 5-of-6 count was decided by an
equality. This reruns the same six cells with twelve seeds, which is the same
seed pool the N=5 grid uses.

Reads nothing; writes 05_results/e7_nscaling_12seed.json and e7_rows12.jsonl.
Per-cell flush, so an interruption loses at most the current cell.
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

OUT = paths.RESULTS
LOG = paths.log_path("e7_nscaling_12seed.log")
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
    fn = int(((p == 0) & (t == 1)).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return dict(f1=f1, det=(tp + fp) / (n * (n - 1)))


def main():
    from data.ou_process import ou_process
    from causal_discovery.granger import granger
    from causal_discovery.placy import PLACy

    N, L, LAG, TAUC, PEDGE, POST, WIN = 10, 5000, 5, 5.0, 0.5, True, 50
    CELLS = [(C, sb) for C in (0.2, 0.4, 0.6) for sb in (0.0, 1.0)]
    SEEDS = range(12)

    rows = []
    fh = open(os.path.join(OUT, "e7_rows12.jsonl"), "w", encoding="utf-8")
    t0 = time.time()
    for C, sb in CELLS:
        for seed in SEEDS:
            np.random.seed(10000 + seed)
            d = ou_process(n_vars=N, length=L, prob_edge=PEDGE, lag=LAG,
                           causal_strength=C, post_causality=POST,
                           σ_g=1.0, σ_b=sb, tau_c=TAUC, stationary=True)
            proc, truth = d["process"], d["causal_matrix"]
            m_g = metrics(granger(proc, max_lags=10), truth)
            m_p = metrics(PLACy(proc, max_lags=10, window_length=WIN, stride=1),
                          truth)
            rec = dict(N=N, C=C, sb=sb, seed=seed, n_true=int(truth.sum()),
                       f1_raw=m_g["f1"], f1_P=m_p["f1"],
                       det_raw=m_g["det"], det_P=m_p["det"])
            rows.append(rec)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
        log(f"C={C} sb={sb} done ({time.time() - t0:.0f}s)")

    log(f"\n=== N={N}: threshold 1/N = {1.0 / N:.3f}, 12 seeds ===")
    log(f"{'C':>4} {'sb':>4} {'f1_raw':>7} {'f1_P':>7} {'det_raw':>8} "
        f"{'det_P':>7} {'sd(det_P)':>9} {'sd(F1_P)':>8} {'pass':>5}")
    agg = {}
    for C, sb in CELLS:
        s = [r for r in rows if r["C"] == C and r["sb"] == sb]
        dets = [r["det_P"] for r in s]
        f1s = [r["f1_P"] for r in s]
        m = dict(f1_raw=float(np.mean([r["f1_raw"] for r in s])),
                 f1_P=float(np.mean(f1s)),
                 det_raw=float(np.mean([r["det_raw"] for r in s])),
                 det_P=float(np.mean(dets)),
                 sd_det_P=float(np.std(dets, ddof=1)),
                 sd_f1_P=float(np.std(f1s, ddof=1)),
                 n=len(s))
        agg[f"C={C}_sb={sb}"] = m
        log(f"{C:>4} {sb:>4} {m['f1_raw']:>7.3f} {m['f1_P']:>7.3f} "
            f"{m['det_raw']:>8.3f} {m['det_P']:>7.3f} {m['sd_det_P']:>9.4f} "
            f"{m['sd_f1_P']:>8.3f} {str(m['det_P'] >= 1.0 / N):>5}")

    with open(os.path.join(OUT, "e7_nscaling_12seed.json"), "w", encoding="utf-8") as f:
        json.dump(dict(rows=rows, agg=agg, N=N, thr=1.0 / N, seeds=12),
                  f, indent=2, ensure_ascii=False)
    log("\nwritten -> 05_results/e7_nscaling_12seed.json")


if __name__ == "__main__":
    main()
    _fh.close()
