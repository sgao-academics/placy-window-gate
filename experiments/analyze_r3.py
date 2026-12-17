"""Summaries for the R3 probes (run_r3.py).

Reads results/e4_rows_det16.jsonl (the 12-seed reference grid of Table II) and
results/e11_rows.jsonl (the probes), and prints:

  * one S16-style row per regime: crossing in each noise colour, gate accuracy
  * the extended coupling grid (reference rows + C in {0.02, 1.5, 2.0})
  * the seed-densified crossing: C in {0.3,...,0.6} with 40 seeds instead of 12,
    bootstrap interval of C* and of the colour difference, per-cell Wilcoxon
  * N = 20 gate replays on two topologies

Writes results/e11_summary.json.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths  # noqa: E402

R = paths.RESULTS
C8 = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0]


def load_jsonl(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def zero_crossing(xs, ys):
    for i in range(len(xs) - 1):
        if ys[i] < 0 <= ys[i + 1]:
            x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
            return x0 + (0 - y0) * (x1 - x0) / (y1 - y0) if y1 != y0 else x0
    return float("nan")


def cell_mean(rows, C, sb, key):
    s = [r for r in rows if r["C"] == C and r["sb"] == sb]
    return float(np.mean([r[key] for r in s])) if s else float("nan")


def summarize(rows, N=5, Cs=None):
    """Per-colour crossing and gate accuracy for one set of rows."""
    Cs = Cs or sorted({r["C"] for r in rows})
    out = {}
    for sb in sorted({r["sb"] for r in rows}):
        ys = [cell_mean(rows, C, sb, "f1_P") - cell_mean(rows, C, sb, "f1_raw") for C in Cs]
        good = n = 0
        for C in Cs:
            s = [r for r in rows if r["C"] == C and r["sb"] == sb]
            if not s:
                continue
            ft = np.mean([r["f1_raw"] for r in s]); fs = np.mean([r["f1_P"] for r in s])
            dt = np.mean([r["det_raw"] for r in s]); ds = np.mean([r["det_P"] for r in s])
            use_s = bool(ds >= 1.0 / N and dt > ds)
            good += int(use_s == (fs > ft)); n += 1
        out[sb] = dict(ys=ys, crossing=zero_crossing(Cs, ys), gate_right=good, n_cells=n)
    return out


def main():
    ref = load_jsonl("e4_rows_det16.jsonl")
    e11 = load_jsonl("e11_rows.jsonl")
    print(f"reference rows {len(ref)}, e11 rows {len(e11)}")
    res = {"regimes": {}, "cext": {}, "dense": {}, "n20": {}}

    # ---------- one row per regime ----------
    print("\n=== per regime (16 cells, 12 seeds) ===")
    print(f"{'regime':>10} {'sb':>4} {'C*w':>7} {'gate':>6} | "
          f"{'C*c':>7} {'gate':>6}")
    names = []
    for r in e11:
        if r["regime"] not in names:
            names.append(r["regime"])
    for nm in names:
        rows = [r for r in e11 if r["regime"] == nm]
        if nm in ("cext", "dense", "n20_dag", "n20_ring"):
            continue
        s = summarize(rows, N=5)
        s0 = s.get(0.0, {}); s1 = s.get(1.0, {})
        res["regimes"][nm] = {str(k): v for k, v in s.items()}
        print(f"{nm:>10} {'0':>4} {s0.get('crossing', float('nan')):>7.3f} "
              f"{str(s0.get('gate_right')) + '/' + str(s0.get('n_cells')):>6} | "
              f"{s1.get('crossing', float('nan')):>7.3f} "
              f"{str(s1.get('gate_right')) + '/' + str(s1.get('n_cells')):>6}")

    # ---------- extended coupling grid ----------
    ce = [r for r in e11 if r["regime"] == "cext"]
    if ce:
        both = ref + ce
        Cs = sorted({r["C"] for r in both})
        s = summarize(both, N=5, Cs=Cs)
        print("\n=== extended coupling grid: C in", Cs, "===")
        for sb in (0.0, 1.0):
            ys = s[sb]["ys"]
            print(f"  sb={sb}: crossing {s[sb]['crossing']:.3f} gate "
                  f"{s[sb]['gate_right']}/{s[sb]['n_cells']}")
            for C in (0.02, 0.05, 1.0, 1.5, 2.0):
                ft = cell_mean(both, C, sb, "f1_raw"); fs = cell_mean(both, C, sb, "f1_P")
                print(f"     C={C:<5} F1_T {ft:.3f} F1_S {fs:.3f} d={fs - ft:+.3f}")
        res["cext"] = {str(k): {kk: vv for kk, vv in v.items() if kk != 'ys'}
                       for k, v in s.items()}

    # ---------- seed-densified crossing ----------
    de = [r for r in e11 if r["regime"] == "dense"]
    if de:
        both = ref + de
        s = summarize(both, N=5)
        print("\n=== seed-densified grid: 40 seeds at C in {0.3..0.6} ===")
        for sb in (0.0, 1.0):
            print(f"  sb={sb}: crossing {s[sb]['crossing']:.4f}")
        # bootstrap: resample seeds inside each cell
        cells = {}
        for r in both:
            cells.setdefault((r["C"], r["sb"]), []).append(r)
        rng = np.random.default_rng(20261217)
        Cs = C8
        cs0, cs1, dif = [], [], []
        for _ in range(1000):
            cross = {}
            for sb in (0.0, 1.0):
                ys = []
                for C in Cs:
                    s_ = cells[(C, sb)]
                    pick = rng.integers(0, len(s_), len(s_))
                    ys.append(np.mean([s_[i]["f1_P"] - s_[i]["f1_raw"] for i in pick]))
                cross[sb] = zero_crossing(Cs, ys)
            if np.isfinite(cross[0.0]) and np.isfinite(cross[1.0]):
                cs0.append(cross[0.0]); cs1.append(cross[1.0])
                dif.append(cross[0.0] - cross[1.0])
        print(f"  valid draws {len(dif)}/1000")
        print(f"  white  C* 95%CI [{np.percentile(cs0, 2.5):.3f}, {np.percentile(cs0, 97.5):.3f}]")
        print(f"  color  C* 95%CI [{np.percentile(cs1, 2.5):.3f}, {np.percentile(cs1, 97.5):.3f}]")
        print(f"  difference  95%CI [{np.percentile(dif, 2.5):.3f}, {np.percentile(dif, 97.5):.3f}]")
        res["dense"] = dict(cross=s, n_valid=len(dif),
                            white_ci=[float(np.percentile(cs0, 2.5)), float(np.percentile(cs0, 97.5))],
                            colored_ci=[float(np.percentile(cs1, 2.5)), float(np.percentile(cs1, 97.5))],
                            diff_ci=[float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))])
        print("\n  per-cell Wilcoxon (time vs spectral) with 12 vs 40 seeds:")
        for C in (0.3, 0.4, 0.5, 0.6):
            for sb in (0.0, 1.0):
                old = [r for r in ref if r["C"] == C and r["sb"] == sb]
                new = [r for r in both if r["C"] == C and r["sb"] == sb]
                def wp(rows):
                    a = np.array([r["f1_raw"] for r in rows]); b = np.array([r["f1_P"] for r in rows])
                    return float(wilcoxon(a, b).pvalue), float(np.mean(b - a))
                p12, d12 = wp(old); p40, d40 = wp(new)
                print(f"    C={C} sb={sb}: n={len(old)} p={p12:.2e} d={d12:+.3f} | "
                      f"n={len(new)} p={p40:.2e} d={d40:+.3f}")

    # ---------- N = 20 ----------
    for nm in ("n20_dag", "n20_ring"):
        rows = [r for r in e11 if r["regime"] == nm]
        if not rows:
            continue
        print(f"\n=== {nm} (N=20, 1/N=0.05) ===")
        for sb in (0.0, 1.0):
            for C in (0.2, 0.4, 0.6):
                s = [r for r in rows if r["C"] == C and r["sb"] == sb]
                if not s:
                    continue
                ft = np.mean([r["f1_raw"] for r in s]); fs = np.mean([r["f1_P"] for r in s])
                dt = np.mean([r["det_raw"] for r in s]); ds = np.mean([r["det_P"] for r in s])
                use_s = bool(ds >= 1.0 / 20 and dt > ds)
                print(f"  sb={sb} C={C}: F1_T {ft:.3f} F1_S {fs:.3f} det_T {dt:.3f} "
                      f"det_S {ds:.3f} use_s={use_s} right={use_s == (fs > ft)}")
        s = summarize(rows, N=20)
        res["n20"][nm] = {str(k): {kk: vv for kk, vv in v.items() if kk != 'ys'}
                          for k, v in s.items()}

    with open(os.path.join(R, "e11_summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    print("\nwritten -> results/e11_summary.json")


if __name__ == "__main__":
    main()
