"""Series length: does the boundary depend on L = 5000?

The reviewer's C-b asks about the parameter range: N in {5, 10}, L = 5000, the C grid,
l in 30..500.  This driver holds everything fixed except the series length, which is
varied to 2500 and 10000, and re-measures the 16-cell phase diagram with the released
decision functions.

Output: ``results/e10b_len.jsonl`` (per-seed rows), ``results/e10b_len.json`` (per-cell
and crossing summary), ``logs/run_len.log``.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths  # noqa: E402

paths.add_import_paths(os.path.dirname(os.path.abspath(__file__)))

LOG = paths.log_path("run_len.log")
_fh = open(LOG, "w", encoding="utf-8")


def log(m):
    _fh.write(str(m) + "\n")
    _fh.flush()


N, TAUC, PEDGE, POST, WIN, LAG = 5, 5.0, 0.5, True, 50, 5
C_L = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0]
SB = [0.0, 1.0]
SEEDS = range(12)
LENGTHS = [2500, 10000]
N_OFF = N * (N - 1)


def metrics(pred, true):
    n = true.shape[0]
    off = ~np.eye(n, dtype=bool)
    p, t = pred[off].astype(int), true[off].astype(int)
    tp = int(((p == 1) & (t == 1)).sum()); fp = int(((p == 1) & (t == 0)).sum())
    fn = int(((p == 0) & (t == 1)).sum()); tn = int(((p == 0) & (t == 0)).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else float("nan")
    tpr = tp / (tp + fn) if (tp + fn) else float("nan")
    return dict(f1=f1, tnr=tnr, tpr=tpr, tp=tp, fp=fp, fn=fn, tn=tn)


def zero_crossing(xs, ys):
    for i in range(len(xs) - 1):
        if ys[i] < 0 <= ys[i + 1]:
            x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
            return x0 + (0 - y0) * (x1 - x0) / (y1 - y0) if y1 != y0 else x0
    return float("nan")


def rule(det_s, det_t):
    return det_s >= 1.0 / N and det_t > det_s


def main():
    from oup_det import ou_process_det
    from causal_discovery.granger import granger
    from causal_discovery.placy import PLACy

    jsonl = os.path.join(paths.RESULTS, "e10b_len.jsonl")
    done = set()
    rows = []
    if os.path.exists(jsonl):
        with open(jsonl, encoding="utf-8") as f:
            rows = [json.loads(x) for x in f if x.strip()]
        done = {(r["L"], r["C"], r["sb"], r["seed"]) for r in rows}
    fh = open(jsonl, "a", encoding="utf-8")

    t0 = time.time()
    for L in LENGTHS:
        for sb in SB:
            for C in C_L:
                for seed in SEEDS:
                    key = (L, C, sb, seed)
                    if key in done:
                        continue
                    np.random.seed(10000 + seed)
                    d = ou_process_det(n_vars=N, length=L, prob_edge=PEDGE, lag=LAG,
                                       causal_strength=C, post_causality=POST,
                                       σ_g=1.0, σ_b=sb, tau_c=TAUC, stationary=True,
                                       rng_seed=10000 + seed)
                    proc, truth = d["process"], d["causal_matrix"]
                    cm_t = granger(proc, max_lags=10)
                    cm_s = PLACy(proc, max_lags=10, window_length=WIN, stride=1)
                    mt, ms = metrics(cm_t, truth), metrics(cm_s, truth)
                    row = dict(L=L, C=C, sb=sb, seed=seed, n_edges=int(truth.sum()),
                               f1_raw=mt["f1"], f1_P=ms["f1"],
                               tpr_raw=mt["tpr"], tpr_P=ms["tpr"],
                               tnr_raw=mt["tnr"], tnr_P=ms["tnr"],
                               det_raw=(mt["tp"] + mt["fp"]) / N_OFF,
                               det_P=(ms["tp"] + ms["fp"]) / N_OFF)
                    rows.append(row)
                    done.add(key)
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                log(f"L={L} sb={sb} C={C} done ({time.time() - t0:.0f}s)")
    fh.close()

    out = []
    for L in LENGTHS:
        for sb in SB:
            cells = []
            good = 0
            for C in C_L:
                s = [r for r in rows if r["L"] == L and r["sb"] == sb and r["C"] == C]
                f_t = float(np.mean([r["f1_raw"] for r in s]))
                f_s = float(np.mean([r["f1_P"] for r in s]))
                d_t = float(np.mean([r["det_raw"] for r in s]))
                d_s = float(np.mean([r["det_P"] for r in s]))
                use_s = rule(d_s, d_t)
                good += int(bool(use_s) == (f_s > f_t))
                cells.append(dict(C=C, f1_t=f_t, f1_s=f_s, det_t=d_t, det_s=d_s,
                                  use_s=bool(use_s)))
            ys = [c["f1_s"] - c["f1_t"] for c in cells]
            out.append(dict(L=L, sb=sb, cells=cells,
                            crossing=zero_crossing(C_L, ys), gate_right=good))

    log("\n=== crossing per length ===")
    for g in out:
        log(f"L={g['L']:>6} sb={g['sb']} crossing={g['crossing']:.4f} gate {g['gate_right']}/8")

    with open(os.path.join(paths.RESULTS, "e10b_len.json"), "w", encoding="utf-8") as f:
        json.dump(dict(configuration=dict(N=N, prob_edge=PEDGE, tau_c=TAUC, sigma_g=1.0,
                                          window=WIN, stride=1, max_lags=10,
                                          seeds=len(SEEDS)),
                       lengths=out), f, indent=1)
    log(f"written -> results/e10b_len.json ({len(rows)} rows)")


if __name__ == "__main__":
    main()
    _fh.close()
