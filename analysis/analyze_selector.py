"""Evaluate the parameter-free selection rule against always-time, always-spectral
and the per-cell oracle.

The rule (only the two branches' edge counts, no truth)
------------------------------------------------------
    det_s = |E_spectral| / (N(N-1))         spectral detection rate
    det_t = |E_time|     / (N(N-1))         time-domain detection rate
    if det_s >= 1/N and det_t > det_s:  take the spectral branch
    else:                               take the time-domain branch

What the two conditions mean
----------------------------
1. det_s >= 1/N. The spectral branch still carries something. 1/N is "one incoming
   edge per node on average"; below it the compression has removed the causal
   signal (recall near zero) and the spectral output cannot be trusted.
2. det_t > det_s. The time-domain branch is the greedier one. Over-linking is the
   dominant failure mode of causal discovery (see the calibration: the realized
   rate reaches 0.72 at a nominal 0.05 under colored noise), so when both branches
   are viable, take the more conservative one.

The rule has no continuous parameter to fit: 1/N is a sparsity prior and the second
condition is a comparison. A leave-one-C-out threshold is nevertheless reported as a
sensitivity check, and it scores worse than always-time.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths  # noqa: E402

RES = paths.RESULTS
LOG = paths.log_path("analyze_selector.log")
_fh = open(LOG, "w", encoding="utf-8")


def log(m):
    _fh.write(str(m) + "\n")
    _fh.flush()


def load_rows():
    p = os.path.join(RES, "e4_selector.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)["rows"]
    q = os.path.join(RES, "e4_rows.jsonl")
    with open(q, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rule(det_s, det_t, N):
    return det_s >= 1.0 / N and det_t > det_s


def main():
    rows = load_rows()
    N = 5
    Cs = sorted({r["C"] for r in rows})
    SBs = sorted({r["sb"] for r in rows})

    cells = {}
    for r in rows:
        cells.setdefault((r["C"], r["sb"]), []).append(r)

    log(f"=== per-cell decision (N={N}, threshold 1/N={1/N:.3f}) ===")
    log(f"{'C':>5} {'sb':>4} {'det_t':>7} {'det_s':>7} {'pick':>8} "
        f"{'F1_raw':>7} {'F1_sel':>7} {'F1_orac':>8} {'gain':>7}")
    picks = []
    for C in Cs:
        for sb in SBs:
            s = cells[(C, sb)]
            det_t = float(np.mean([r["det_raw"] for r in s]))
            det_s = float(np.mean([r["det_P"] for r in s]))
            use_s = rule(det_s, det_t, N)
            f_raw = [r["f1_raw"] for r in s]
            f_p = [r["f1_P"] for r in s]
            f_sel = f_p if use_s else f_raw
            f_or = [max(a, b) for a, b in zip(f_raw, f_p)]
            picks.append(dict(C=C, sb=sb, det_t=det_t, det_s=det_s,
                              use_s=use_s, f_sel=f_sel, f_raw=f_raw, f_p=f_p,
                              f_or=f_or))
            log(f"{C:>5} {sb:>4} {det_t:>7.3f} {det_s:>7.3f} "
                f"{'spectral' if use_s else 'time':>8} "
                f"{np.mean(f_raw):>7.3f} {np.mean(f_sel):>7.3f} "
                f"{np.mean(f_or):>8.3f} "
                f"{np.mean(f_sel) - np.mean(f_raw):>+7.3f}")

    all_sel = np.concatenate([p["f_sel"] for p in picks])
    all_raw = np.concatenate([p["f_raw"] for p in picks])
    all_p = np.concatenate([p["f_p"] for p in picks])
    all_or = np.concatenate([p["f_or"] for p in picks])

    log("\n=== pooled (seed-paired, n=%d) ===" % len(all_sel))
    log(f"always-time      F1 = {all_raw.mean():.4f} +- {all_raw.std(ddof=1):.4f}")
    log(f"always-spectral  F1 = {all_p.mean():.4f} +- {all_p.std(ddof=1):.4f}")
    log(f"oracle (per cell) F1 = {all_or.mean():.4f}")
    log(f"selection rule   F1 = {all_sel.mean():.4f} +- {all_sel.std(ddof=1):.4f}")
    d = all_sel - all_raw
    p = float(wilcoxon(d).pvalue) if not np.allclose(d, 0) else 1.0
    log(f"rule - always-time : delta={d.mean():+.4f}  wilcoxon p={p:.4g}")
    log(f"rule vs oracle     : {all_or.mean() - all_sel.mean():+.4f}")

    # ---- sensitivity: leave-one-C-out threshold ----
    log("\n=== sensitivity: leave-one-C-out optimal threshold thr (det_s >= thr) ===")
    log(f"{'held C':>7} {'thr*':>6} {'F1_LOO':>8} {'F1_raw':>8} {'diff':>7}")
    loo_sel, loo_raw = [], []
    for held in Cs:
        train = [p for p in picks if p["C"] != held]
        test = [p for p in picks if p["C"] == held]
        best = (-1, None)
        for thr in np.arange(0.0, 0.65, 0.005):
            v = []
            for q in train:
                v.extend(q["f_p"] if (q["det_s"] >= thr and q["det_t"] > q["det_s"])
                         else q["f_raw"])
            if np.mean(v) > best[0]:
                best = (float(np.mean(v)), float(thr))
        thr = best[1]
        for q in test:
            use_s = q["det_s"] >= thr and q["det_t"] > q["det_s"]
            loo_sel.extend(q["f_p"] if use_s else q["f_raw"])
            loo_raw.extend(q["f_raw"])
        log(f"{held:>7} {thr:>6.3f} {np.mean(loo_sel):>8.3f} "
            f"{np.mean(loo_raw):>8.3f} {np.mean(loo_sel) - np.mean(loo_raw):>+7.3f}")
    log(f"\nleave-one-C-out pooled F1 = {np.mean(loo_sel):.4f} "
        f"(always-time {np.mean(loo_raw):.4f})")

    with open(os.path.join(RES, "e4_selector_eval.json"), "w", encoding="utf-8") as f:
        json.dump(dict(
            picks=[{k: v for k, v in p.items()} for p in picks],
            summary=dict(always_time=float(all_raw.mean()),
                         always_spectral=float(all_p.mean()),
                         oracle=float(all_or.mean()),
                         selector=float(all_sel.mean()),
                         delta_vs_time=float(d.mean()),
                         p_vs_time=p,
                         loo_thr=float(np.mean(loo_sel)),
                         thr_default=1.0 / N),
        ), f, indent=2, ensure_ascii=False)
    log(f"written -> {RES}/e4_selector_eval.json")


if __name__ == "__main__":
    main()
    _fh.close()
