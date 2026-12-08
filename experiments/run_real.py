"""Real-data check on the CausalRivers Bavarian network.

Eight gauging stations on the Danube, edges directed upstream to downstream, seven
true edges, daily discharge over 1826 days. Both branches are scored against the
river topology, and the gate's decision is compared with the branch that actually
scores higher.

Windowing
---------
Windows are 500 days long and start every 100 days, so consecutive windows overlap
by 400 days. Twelve windows fit in 1826 days. The overlap is deliberate: it keeps
the window count high enough for a sign test to be informative, at the cost of the
windows being dependent, which is why the paper describes the sign test as
descriptive rather than exact.

Truth
-----
The arrays in data/rivers/ were built from the CausalRivers release by
build_rivers.py; see docs/DATA.md for provenance.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths  # noqa: E402

paths.add_import_paths(os.path.dirname(os.path.abspath(__file__)))

OUT = paths.RESULTS
LOG = paths.log_path("run_real.log")
DATA = os.path.join(paths.DATA, "rivers")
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
    return dict(f1=f1, tnr=tnr, tpr=tpr, det=(tp + fp) / (n * (n - 1)))


def main():
    from causal_discovery.granger import granger
    from causal_discovery.placy import PLACy
    from gatelib import gate_stats

    proc = np.load(os.path.join(DATA, "rivers_proc.npy"))
    truth = np.load(os.path.join(DATA, "rivers_truth.npy"))
    N, T = proc.shape
    L, MAXLAGS, WIN = 500, 10, 50
    starts = [i * 100 for i in range(12) if i * 100 + L <= T]
    log(f"data {proc.shape} true edges={int(truth.sum())} windows={len(starts)}")

    rows = []
    for s0 in starts:
        seg = proc[:, s0:s0 + L]
        cm_g = granger(seg, max_lags=MAXLAGS)
        cm_p = PLACy(seg, max_lags=MAXLAGS, window_length=WIN, stride=1)
        m_g, m_p = metrics(cm_g, truth), metrics(cm_p, truth)
        g = gate_stats(seg, MAXLAGS)
        rows.append(dict(start=s0, f1_g=m_g["f1"], f1_p=m_p["f1"],
                         tnr_g=m_g["tnr"], tnr_p=m_p["tnr"],
                         tpr_g=m_g["tpr"], tpr_p=m_p["tpr"],
                         det_g=m_g["det"], det_p=m_p["det"],
                         g_raw_med=g["raw_median"], g_corr=g["g"]))
        log(f"start={s0:>4} F1 g={m_g['f1']:.3f} p={m_p['f1']:.3f} | "
            f"TNR g={m_g['tnr']:.3f} p={m_p['tnr']:.3f} | "
            f"TPR g={m_g['tpr']:.3f} p={m_p['tpr']:.3f} | "
            f"det g={m_g['det']:.3f} p={m_p['det']:.3f}")

    f1g = float(np.mean([r["f1_g"] for r in rows]))
    f1p = float(np.mean([r["f1_p"] for r in rows]))
    log(f"\nF1 time {f1g:.3f} +/- {np.std([r['f1_g'] for r in rows], ddof=1):.3f}")
    log(f"F1 spec {f1p:.3f} +/- {np.std([r['f1_p'] for r in rows], ddof=1):.3f}")

    with open(f"{OUT}/e6_real.json", "w", encoding="utf-8") as f:
        json.dump(dict(rows=rows), f, indent=2, ensure_ascii=False)
    log(f"\nwritten -> {OUT}/e6_real.json")


if __name__ == "__main__":
    main()
    _fh.close()
