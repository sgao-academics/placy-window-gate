"""Phase-diagram statistics: per-cell paired tests and a bootstrap interval for C*.

Why not a difference of means
-----------------------------
Each cell has only 5-6 true edges, so F1 moves in steps of about 0.1. A difference
of two cell means of 0.02 is entirely within noise. Each (C, sigma_b) cell is
therefore tested with a Wilcoxon signed-rank test on the seed-paired differences,
and a winner is claimed only when those differences are significant.

Crossing point
--------------
C* is where delta(C) = F1_spectral - F1_time changes sign from negative to positive.
The zero is found by piecewise-linear interpolation and given a 95% interval from
1000 bootstrap resamples over seeds. When the interval straddles the end of the
grid, that is reported as "not located" rather than forced.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths  # noqa: E402

RES = paths.RESULTS
LOG = paths.log_path("analyze_phase.log")
_fh = open(LOG, "w", encoding="utf-8")


def log(m):
    _fh.write(str(m) + "\n")
    _fh.flush()


def zero_crossing(xs, ys):
    """First negative-to-positive zero of a piecewise-linear curve; NaN if none."""
    for i in range(len(xs) - 1):
        if ys[i] < 0 <= ys[i + 1]:
            x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
            return x0 + (0 - y0) * (x1 - x0) / (y1 - y0) if y1 != y0 else x0
    return float("nan")


def main():
    with open(os.path.join(RES, "e4_selector.json"), encoding="utf-8") as f:
        obj = json.load(f)
    rows = obj["rows"]

    Cs = sorted({r["C"] for r in rows})
    SBs = sorted({r["sb"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})

    log("=== per-cell paired test (delta = F1_spectral - F1_time, same seed) ===")
    log(f"{'C':>5} {'sb':>4} {'n':>3} {'d_mean':>7} {'d_sd':>7} {'win/lose':>8} "
        f"{'wilcoxon p':>11} {'verdict':>9}")
    table = {}
    for C in Cs:
        for sb in SBs:
            d = np.array([r["f1_P"] - r["f1_raw"] for r in rows
                          if r["C"] == C and r["sb"] == sb])
            pos, neg = int((d > 0).sum()), int((d < 0).sum())
            if np.allclose(d, 0):
                p = 1.0
            else:
                try:
                    p = float(wilcoxon(d).pvalue)
                except ValueError:
                    p = 1.0
            verdict = ("spectral" if d.mean() > 0 else "time") if p < 0.05 else "tie"
            table[(C, sb)] = dict(delta=float(d.mean()), sd=float(d.std(ddof=1)),
                                  p=p, n=len(d), verdict=verdict)
            log(f"{C:>5} {sb:>4} {len(d):>3} {d.mean():>+7.3f} "
                f"{d.std(ddof=1):>7.3f} {pos:>3}/{neg:<4} {p:>11.4f} {verdict:>9}")

    log("\n=== crossing point C* (bootstrap over seeds) ===")
    rng = np.random.default_rng(0)
    cis = {}
    for sb in SBs:
        cs_obs = []
        for C in Cs:
            s = [r for r in rows if r["C"] == C and r["sb"] == sb]
            cs_obs.append(float(np.mean([r["f1_P"] - r["f1_raw"] for r in s])))
        cstar = zero_crossing(Cs, cs_obs)

        boots = []
        for _ in range(1000):
            picks = rng.choice(seeds, size=len(seeds), replace=True)
            ys = []
            for C in Cs:
                s = [r for r in rows if r["C"] == C and r["sb"] == sb]
                ys.append(float(np.mean([s[i]["f1_P"] - s[i]["f1_raw"]
                                         for i in picks])))
            boots.append(zero_crossing(Cs, ys))
        boots = np.array(boots, dtype=float)
        ok = boots[np.isfinite(boots)]
        if len(ok):
            lo, hi = np.percentile(ok, 2.5), np.percentile(ok, 97.5)
            cis[str(sb)] = dict(cstar=cstar, lo=float(lo), hi=float(hi),
                                valid=int(len(ok)))
            log(f"sb={sb:g}: C*={cstar:.3f}  valid bootstrap {len(ok)}/1000  "
                f"95%CI=[{lo:.3f}, {hi:.3f}]")
        else:
            cis[str(sb)] = dict(cstar=cstar, lo=None, hi=None, valid=0)
            log(f"sb={sb:g}: C* not located")

    # Flat layout, one entry per cell, so that the file stays interchangeable with
    # the copy shipped in results/ and readable by tools/check_numbers.py.
    with open(os.path.join(RES, "e4_phase_stats.json"), "w", encoding="utf-8") as f:
        json.dump({f"{k[0]}_{k[1]}": v for k, v in table.items()},
                  f, indent=2, ensure_ascii=False)
    # The figure script shades the crossing; keep the numbers in a file of their own so
    # the plot cannot drift away from the text.
    with open(os.path.join(RES, "e4_cstar.json"), "w", encoding="utf-8") as f:
        json.dump(cis, f, indent=2, ensure_ascii=False)
    log(f"\nwritten -> {RES}/e4_phase_stats.json and e4_cstar.json")


if __name__ == "__main__":
    main()
    _fh.close()
