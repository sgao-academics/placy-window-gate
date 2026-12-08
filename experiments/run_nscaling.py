"""Dimension check: does the 1/N threshold of the gate still hold at N = 10?

The gate admits the spectral branch when its detection rate reaches 1/N. The prior
behind 1/N is "at least one incoming edge per node on average". If the rule were a
coincidence of N=5, changing N would break it.

Criteria
--------
1. At weak coupling (C=0.2) the spectral detection rate should sit below 1/N.
2. At strong coupling (C=0.6) it should sit above.
3. The two branches should rank the same way as at N=5.

Cost: N=10 raises the number of ordered pairs from 20 to 90 and the spectral
branch costs about 4.5x more, so this is two seeds per cell over six cells: a
check on the threshold, not a replication of the phase diagram.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths  # noqa: E402

paths.add_import_paths(os.path.dirname(os.path.abspath(__file__)))

OUT = paths.RESULTS
LOG = paths.log_path("run_nscaling.log")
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
    SEEDS = range(2)

    rows = []
    fh = open(f"{OUT}/e7_rows.jsonl", "w", encoding="utf-8")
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
    fh.close()

    log(f"\n=== N={N}: gate threshold 1/N = {1.0 / N:.3f} ===")
    log(f"{'C':>4} {'sb':>4} {'f1_raw':>7} {'f1_P':>7} {'det_raw':>8} "
        f"{'det_P':>7} {'spectral admissible?':>20}")
    for C, sb in CELLS:
        s = [r for r in rows if r["C"] == C and r["sb"] == sb]
        m = {k: float(np.mean([r[k] for r in s])) for k in
             ("f1_raw", "f1_P", "det_raw", "det_P")}
        ok = "yes" if m["det_P"] >= 1.0 / N else "no"
        log(f"{C:>4} {sb:>4} {m['f1_raw']:>7.3f} {m['f1_P']:>7.3f} "
            f"{m['det_raw']:>8.3f} {m['det_P']:>7.3f} {ok:>20}")

    with open(f"{OUT}/e7_nscaling.json", "w", encoding="utf-8") as f:
        json.dump(dict(rows=rows, N=N, thr=1.0 / N), f, indent=2,
                  ensure_ascii=False)
    log(f"\nwritten -> {OUT}/e7_nscaling.json")


if __name__ == "__main__":
    main()
    _fh.close()
