"""Equivalence check between the p-value reimplementation and the reference calls.

This step cannot be skipped. Every calibration curve rests on these p-values; if
they do not reproduce the reference adjacency at a fixed threshold, the
calibration result is not a statement about the reference method.

Three seeds, colored noise on, so both branches are exercised.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths  # noqa: E402

paths.add_import_paths(os.path.dirname(os.path.abspath(__file__)))

from pvals import granger_pvals, placy_pvals, to_adj  # noqa: E402

LOG = paths.log_path("run_equiv.log")
_fh = open(LOG, "w", encoding="utf-8")


def log(m):
    _fh.write(str(m) + "\n")
    _fh.flush()


def main():
    from data.ou_process import ou_process
    from causal_discovery.granger import granger
    from causal_discovery.placy import PLACy

    ok_g = ok_p = 0
    for seed in range(3):
        np.random.seed(10000 + seed)
        d = ou_process(n_vars=5, length=5000, prob_edge=0.5, lag=5,
                       causal_strength=0.5, post_causality=True,
                       σ_g=1.0, σ_b=1.0, tau_c=5.0, stationary=True)
        proc = d["process"]

        a_off = granger(proc, max_lags=10)
        pm_g = granger_pvals(proc, 10)
        a_mine = to_adj(pm_g, 0.05)
        same_g = bool(np.array_equal(a_off, a_mine))
        ok_g += same_g
        log(f"[granger seed={seed}] reference edges={int(a_off.sum())} "
            f"reimplementation edges={int(a_mine.sum())} equal={same_g}")
        if not same_g:
            diff = np.argwhere(a_off != a_mine)
            log(f"    differing positions {diff.tolist()[:6]} "
                f"reference={[a_off[i, j] for i, j in diff[:6]]} "
                f"reimplementation={[a_mine[i, j] for i, j in diff[:6]]}")

        p_off = PLACy(proc, max_lags=10, window_length=50, stride=1)
        pm_p = placy_pvals(proc, 50, 1, 10)
        a_mine_p = to_adj(pm_p, 0.05)
        same_p = bool(np.array_equal(p_off, a_mine_p))
        ok_p += same_p
        log(f"[PLACy   seed={seed}] reference edges={int(p_off.sum())} "
            f"reimplementation edges={int(a_mine_p.sum())} equal={same_p}")
        if not same_p:
            diff = np.argwhere(p_off != a_mine_p)
            log(f"    differing positions {diff.tolist()[:6]} "
                f"reference={[p_off[i, j] for i, j in diff[:6]]} "
                f"reimplementation={[a_mine_p[i, j] for i, j in diff[:6]]} "
                f"p={[round(float(pm_p[i, j]), 5) for i, j in diff[:6]]}")

    log(f"\nresult: granger equal {ok_g}/3, PLACy equal {ok_p}/3")


if __name__ == "__main__":
    main()
    _fh.close()
