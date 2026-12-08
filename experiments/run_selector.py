"""Phase diagram and gate candidates.

Runs both branches over a grid of coupling strengths and noise levels, records
F1 / specificity / sensitivity / detection rate per cell, and collects several
candidate gate quantities so that the choice among them can be made after the
fact instead of assumed.

Design notes
------------
1. The partial R^2 is computed with ``numpy.linalg.lstsq`` (see ``gatelib``), not
   through a statsmodels VAR. An earlier version used statsmodels and silently
   converted exceptions into NaNs, which degenerated the gate.
2. The raw partial R^2 is contaminated by noise color: with the colored component
   present every series is close to a unit root, and cross-variable lags inflate
   the statistic through spurious regression (baseline about 0.11 without the
   colored component, about 0.33 with). The circular-shift null of ``gatelib``
   removes most of that baseline.
3. Because no single candidate separates the two regimes cleanly, several are
   recorded and compared by rank correlation with the per-cell F1 difference.

Candidate gate quantities (none of them uses the truth matrix):
  g_raw_med   median uncorrected partial R^2
  g_corr      median partial R^2 after the circular-shift null correction
  det_raw     edges detected by the time-domain branch / (d(d-1))
  det_P       edges detected by the spectral branch / (d(d-1))

Protocol: N=5, L=5000, lag 5, tau_c 5.0, prob_edge 0.5, post-hoc injection,
sigma_g 1.0, window 50, stride 1, 12 seeds per cell.

The generator is ``oup_det``, which is the reference ``ou_process`` with the
colored component seeded explicitly.  The reference calls ``colorednoise`` with
``random_state=None`` and therefore draws from operating-system entropy, so a
fixed NumPy seed does not fix the series under ``sigma_b > 0``.  At
``sigma_b = 0`` the two agree bit for bit (``verify_det.py`` asserts it), so the
white-noise column is exactly what the released code produces.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths  # noqa: E402

paths.add_import_paths(os.path.dirname(os.path.abspath(__file__)))

from gatelib import gate_stats  # noqa: E402

OUT = paths.RESULTS
LOG = paths.log_path("run_selector.log")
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
    tpr = tp / (tp + fn) if (tp + fn) else float("nan")
    return dict(f1=f1, tnr=tnr, tpr=tpr, tp=tp, fp=fp, fn=fn, tn=tn)


def main():
    from oup_det import ou_process_det
    from causal_discovery.granger import granger
    from causal_discovery.placy import PLACy

    N, L, LAG, TAUC, PEDGE, POST, WIN = 5, 5000, 5, 5.0, 0.5, True, 50
    C_L = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0]
    SB = [0.0, 1.0]
    SEEDS = range(12)
    N_OFF = N * (N - 1)

    rows = []
    rows_fh = open(f"{OUT}/e4_rows.jsonl", "w", encoding="utf-8")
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
                cm_raw = granger(proc, max_lags=10)
                cm_P = PLACy(proc, max_lags=10, window_length=WIN, stride=1)
                m_raw, m_P = metrics(cm_raw, truth), metrics(cm_P, truth)
                g = gate_stats(proc, 10)
                rows.append(dict(
                    C=C, sb=sb, seed=seed, n_edges=int(truth.sum()),
                    f1_raw=m_raw["f1"], f1_P=m_P["f1"],
                    tnr_raw=m_raw["tnr"], tnr_P=m_P["tnr"],
                    tpr_raw=m_raw["tpr"], tpr_P=m_P["tpr"],
                    det_raw=(m_raw["tp"] + m_raw["fp"]) / N_OFF,
                    det_P=(m_P["tp"] + m_P["fp"]) / N_OFF,
                    g_raw_med=g["raw_median"], g_corr=g["g"],
                    g_null=g["null_median"],
                ))
                rows_fh.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
                rows_fh.flush()
            log(f"C={C} sb={sb} done ({time.time() - t0:.0f}s)")

    # ---------------- per-cell summary ----------------
    log("\n=== per cell (mean over 12 seeds) ===")
    log(f"{'C':>5} {'sb':>4} {'f1_raw':>7} {'f1_P':>7} {'delta':>7} {'win':>6} "
        f"{'det_raw':>8} {'det_P':>7} {'g_raw':>7} {'g_corr':>7} {'1-tnr_raw':>9}")
    agg = {}
    for C in C_L:
        for sb in SB:
            s = [r for r in rows if r["C"] == C and r["sb"] == sb]
            m = {k: float(np.mean([r[k] for r in s])) for k in
                 ("f1_raw", "f1_P", "det_raw", "det_P",
                  "g_raw_med", "g_corr", "tnr_raw", "tnr_P", "tpr_raw", "tpr_P")}
            m["delta"] = m["f1_P"] - m["f1_raw"]
            m["win"] = "PLaCy" if m["delta"] > 0 else "raw"
            m["one_minus_tnr_raw"] = 1 - m["tnr_raw"]
            m["C"] = C
            m["sb"] = sb
            agg[f"C={C}_sb={sb}"] = m
            log(f"{C:>5} {sb:>4} {m['f1_raw']:>7.3f} {m['f1_P']:>7.3f} "
                f"{m['delta']:>+7.3f} {m['win']:>6} {m['det_raw']:>8.3f} "
                f"{m['det_P']:>7.3f} {m['g_raw_med']:>7.4f} {m['g_corr']:>7.4f} "
                f"{1 - m['tnr_raw']:>9.3f}")

    # ---------------- candidate gate quantities ----------------
    from scipy.stats import spearmanr
    keys = [f"C={C}_sb={sb}" for C in C_L for sb in SB]
    delta = np.array([agg[k]["delta"] for k in keys])
    log("\n=== candidate gate quantity vs delta (across 16 cells) ===")
    cands = {c: np.array([agg[k][c] for k in keys])
             for c in ("det_raw", "det_P", "g_raw_med", "g_corr", "one_minus_tnr_raw")}
    for name, v in cands.items():
        if np.allclose(v, v[0]):
            log(f"{name:>18}: constant, skipped")
            continue
        rho, p = spearmanr(v, delta)
        i0 = [i for i, k in enumerate(keys) if agg[k]["sb"] == 0.0]
        i1 = [i for i, k in enumerate(keys) if agg[k]["sb"] == 1.0]
        r0, _ = spearmanr(v[i0], delta[i0])
        r1, _ = spearmanr(v[i1], delta[i1])
        log(f"{name:>18}: rho={rho:+.3f} (p={p:.4f})  |  sb=0: {r0:+.3f}  sb=1: {r1:+.3f}")

    log("\n=== single-threshold separability (AUC: gate quantity separates delta>0) ===")
    y = (delta > 0).astype(int)
    for name, v in cands.items():
        pos, neg = v[y == 1], v[y == 0]
        if not len(pos) or not len(neg):
            continue
        auc = np.mean([[1.0 if a > b else 0.5 if a == b else 0.0 for b in neg] for a in pos])
        overlap = "yes" if pos.min() < neg.max() else "no"
        log(f"{name:>18}: AUC={auc:.3f}  pos[{pos.min():.3f},{pos.max():.3f}] "
            f"neg[{neg.min():.3f},{neg.max():.3f}]  overlap={overlap}")

    rows_fh.close()
    with open(f"{OUT}/e4_selector.json", "w", encoding="utf-8") as f:
        json.dump(dict(rows=rows, agg=agg), f, indent=2, ensure_ascii=False)
    log(f"\nwritten -> {OUT}/e4_selector.json")


if __name__ == "__main__":
    main()
    _fh.close()
