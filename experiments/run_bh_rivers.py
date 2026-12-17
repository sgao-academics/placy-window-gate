"""Benjamini-Hochberg control on the 12 Danube windows (supplement S6).

S11 applies BH to the synthetic phase diagram; S6 reports the observed river
windows with per-test decisions.  This driver recomputes the two p-value matrices
for each of the 12 windows and scores them twice: per-test at alpha = 0.05 (which
must reproduce results/e6_real.json row for row) and BH at q = 0.05.  It also
replays the 1/N gate on both criteria.

Output: ``results/e12_bh_rivers.json``, ``logs/run_bh_rivers.log``.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths  # noqa: E402

paths.add_import_paths(os.path.dirname(os.path.abspath(__file__)))

from pvals import granger_pvals, placy_pvals  # noqa: E402

DATA = os.path.join(paths.DATA, "rivers")
L, MAXLAGS, WIN = 500, 10, 50


def bh_adj(pm, q):
    flat = pm[~np.isnan(pm)]
    m = flat.size
    adj = np.zeros(pm.shape, dtype=int)
    if m == 0:
        return adj
    ps = np.sort(flat)
    ok = ps <= q * np.arange(1, m + 1) / m
    if not ok.any():
        return adj
    pcut = ps[np.nonzero(ok)[0].max()]
    return ((pm <= pcut) & ~np.isnan(pm)).astype(int)


def metrics(pred, true):
    n = true.shape[0]
    off = ~np.eye(n, dtype=bool)
    p, t = pred[off].astype(int), true[off].astype(int)
    tp = int(((p == 1) & (t == 1)).sum()); fp = int(((p == 1) & (t == 0)).sum())
    fn = int(((p == 0) & (t == 1)).sum()); tn = int(((p == 0) & (t == 0)).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return dict(f1=f1, tnr=tn / (tn + fp) if (tn + fp) else float("nan"),
                tpr=tp / (tp + fn) if (tp + fn) else float("nan"),
                det=(tp + fp) / (n * (n - 1)))


def main():
    proc = np.load(os.path.join(DATA, "rivers_proc.npy"))
    truth = np.load(os.path.join(DATA, "rivers_truth.npy"))
    N, T = proc.shape
    starts = [i * 100 for i in range(12) if i * 100 + L <= T]
    rows = []
    for s0 in starts:
        seg = proc[:, s0:s0 + L]
        pm_t = granger_pvals(seg, MAXLAGS)
        pm_s = placy_pvals(seg, WIN, 1, MAXLAGS)
        rec = dict(start=s0)
        for tag, q in (("pt", None), ("bh", 0.05)):
            a_t = (np.where(np.isnan(pm_t), 1.0, pm_t) < 0.05).astype(int) if tag == "pt" \
                else bh_adj(pm_t, q)
            a_s = (np.where(np.isnan(pm_s), 1.0, pm_s) < 0.05).astype(int) if tag == "pt" \
                else bh_adj(pm_s, q)
            mt, ms = metrics(a_t, truth), metrics(a_s, truth)
            use_s = bool(ms["det"] >= 1.0 / N and mt["det"] > ms["det"])
            rec.update({f"f1_t_{tag}": mt["f1"], f"f1_s_{tag}": ms["f1"],
                        f"det_t_{tag}": mt["det"], f"det_s_{tag}": ms["det"],
                        f"tnr_t_{tag}": mt["tnr"], f"tnr_s_{tag}": ms["tnr"],
                        f"use_s_{tag}": use_s})
        rows.append(rec)
        print(f"start={s0:>4} pt F1 t={rec['f1_t_pt']:.3f} s={rec['f1_s_pt']:.3f} | "
              f"BH F1 t={rec['f1_t_bh']:.3f} s={rec['f1_s_bh']:.3f}", flush=True)

    # compare with the stored per-test record
    ref = json.load(open(os.path.join(paths.RESULTS, "e6_real.json"),
                         encoding="utf-8"))["rows"]
    dmax = max(abs(r["f1_g"] - row["f1_t_pt"]) for r, row in zip(ref, rows))
    dmax2 = max(abs(r["f1_p"] - row["f1_s_pt"]) for r, row in zip(ref, rows))
    print(f"\nreproduction of e6_real.json: max |dF1 time| = {dmax:.2e}, "
          f"max |dF1 spectral| = {dmax2:.2e}")

    def agg(tag):
        ft = np.array([r[f"f1_t_{tag}"] for r in rows])
        fs = np.array([r[f"f1_s_{tag}"] for r in rows])
        use = np.array([r[f"use_s_{tag}"] for r in rows])
        sel = np.where(use, fs, ft)
        right = int(((use & (fs > ft)) | (~use & (ft >= fs))).sum())
        return dict(always_time=float(ft.mean()), always_spec=float(fs.mean()),
                    gate=float(sel.mean()), oracle=float(np.maximum(ft, fs).mean()),
                    n_use_s=int(use.sum()), gate_right=right)
    a = {"pt": agg("pt"), "bh": agg("bh")}
    print("\n=== aggregate over the 12 windows ===")
    for tag in ("pt", "bh"):
        x = a[tag]
        print(f"{tag}: always-time {x['always_time']:.3f} | always-spec {x['always_spec']:.3f} "
              f"| gate {x['gate']:.3f} | oracle {x['oracle']:.3f} | "
              f"spectral windows {x['n_use_s']}/12 | gate right {x['gate_right']}/12")

    with open(os.path.join(paths.RESULTS, "e12_bh_rivers.json"), "w",
              encoding="utf-8") as f:
        json.dump(dict(rows=rows, agg=a, reproduction_max_abs_diff=[dmax, dmax2]),
                  f, indent=2)
    print("\nwritten -> results/e12_bh_rivers.json")


if __name__ == "__main__":
    main()
