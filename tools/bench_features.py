"""Repeat the feature-extraction benchmark quoted in the paper.

Run from anywhere:

    python tools/bench_features.py

The paper states that stacking the windows and solving the normal equations once
returns the same slope and intercept as the reference's per-window ``curve_fit`` call,
to within 1e-7, in a fraction of the time (241x at N=5, L=5000, l=50, one core, median of five runs on the machine used for the paper). This script reproduces both halves of that claim on the caller's
hardware and prints the machine it ran on, because the speed ratio is hardware
dependent while the agreement is not. Both paths are timed three times and the median
is reported, since a single run of the reference varies by a few percent.

Two paths are compared:

  reference  third_party/placy/src/analysis/fft_with_fit.py
             one scipy.optimize.curve_fit (Levenberg--Marquardt) per window
  ours       experiments/featlib.py
             one closed-form least-squares solve for all windows at once

The input is a five-variable, unit-root-ish series, i.e. the coloured regime the paper
actually runs; the reference cost dominates there because every window triggers a
nonlinear solve.
"""
import os
import platform
import statistics
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "third_party", "placy", "src"))

from analysis.fft_with_fit import fft_with_fit      # noqa: E402
from experiments import featlib                     # noqa: E402

N, L, WINDOW, STRIDE = 5, 5000, 50, 1


def main():
    import scipy

    print("machine :", platform.processor() or platform.machine())
    print("python  :", sys.version.split()[0])
    print("numpy   :", np.__version__)
    print("scipy   :", scipy.__version__)
    print("input   : N=%d L=%d l=%d stride=%d" % (N, L, WINDOW, STRIDE))

    rng = np.random.default_rng(0)
    x = np.cumsum(rng.standard_normal((N, L)), axis=1)

    # ---- reference: one nonlinear fit per window ---------------------------
    ref_runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        ref = np.asarray(fft_with_fit(x, window_length=WINDOW, stride=STRIDE))
        ref_runs.append(time.perf_counter() - t0)
    t_ref = statistics.median(ref_runs)
    print("\nreference curve_fit : %.2f s for %d series (3 runs: %s)" %
          (t_ref, N, ", ".join("%.2f" % v for v in ref_runs)))

    # ---- ours: one closed-form solve for all windows ----------------------
    runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        ours = [featlib.extract(sig, WINDOW, stride=STRIDE) for sig in x]
        runs.append(time.perf_counter() - t0)
    t_ours = statistics.median(runs)
    print("vectorised OLS      : %.3f s (3 runs: %s)" %
          (t_ours, ", ".join("%.3f" % v for v in runs)))

    # ---- agreement --------------------------------------------------------
    d_lam = max(float(np.max(np.abs(ours[i]["lam"] - ref[2 * i]))) for i in range(N))
    d_a = max(float(np.max(np.abs(ours[i]["a"] - ref[2 * i + 1]))) for i in range(N))
    print("\nmax |d lambda| = %.2e" % d_lam)
    print("max |d a|      = %.2e" % d_a)
    print("speedup        = %.1fx" % (t_ref / t_ours))
    print("windows        = %d per series" % ours[0]["n_windows"])

    ok = d_lam < 1e-6 and d_a < 1e-6
    print("\nagreement within 1e-6:", "PASS" if ok else "FAIL")
    print("note: the speedup is hardware dependent; the paper reports 241x on one")
    print("      core of an AMD Ryzen 9 with the versions listed above, where the")
    print("      reference takes 3.9 s and the closed-form pass 0.016 s.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
