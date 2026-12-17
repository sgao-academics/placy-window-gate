"""Equivalence of the p-value re-expression with the released decision rules.

The calibration of Sec. V needs the nominal level on the outside, so the two
tests are re-expressed to return the p-value that the released code already
computes before thresholding.  The re-expression is only admissible if, at the
threshold it replaces, it returns the same adjacency as the released function.
That is what this driver measures.

Design
------
For each of 12 seeds and both noise levels (sigma_b = 0 and 1) one series is
generated with ``oup_det`` -- the released generator with the colored component
seeded (bit-identical to the released one at sigma_b = 0, see ``verify_det.py``).
The seeds and the configuration are those of ``run_selector.py`` at C = 0.5, so
the 24 series are the ones behind the C = 0.5 cells of Table I.  On each series
both branches are evaluated twice:

  * the released function (``granger`` / ``PLACy``), which thresholds at 0.05 inside;
  * the p-value re-expression (``pvals``), thresholded outside at 0.05.

The two adjacency matrices are compared element-wise over all N(N - 1) ordered
pairs.  Output: ``results/e5_equiv.json`` (per-series rows and the two counts),
``logs/run_equiv.log``.
"""
import json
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
    from oup_det import ou_process_det
    from causal_discovery.granger import granger
    from causal_discovery.placy import PLACy

    N, L, LAG, TAUC, PEDGE, POST, WIN = 5, 5000, 5, 5.0, 0.5, True, 50
    C = 0.5
    SB = [0.0, 1.0]
    SEEDS = range(12)

    rows = []
    for sb in SB:
        for seed in SEEDS:
            np.random.seed(10000 + seed)
            d = ou_process_det(n_vars=N, length=L, prob_edge=PEDGE, lag=LAG,
                               causal_strength=C, post_causality=POST,
                               σ_g=1.0, σ_b=sb, tau_c=TAUC, stationary=True,
                               rng_seed=10000 + seed)
            proc = d["process"]

            a_g = granger(proc, max_lags=10)
            m_g = to_adj(granger_pvals(proc, 10), 0.05)
            same_g = bool(np.array_equal(a_g, m_g))

            a_p = PLACy(proc, max_lags=10, window_length=WIN, stride=1)
            m_p = to_adj(placy_pvals(proc, WIN, 1, 10), 0.05)
            same_p = bool(np.array_equal(a_p, m_p))

            rows.append(dict(
                sb=sb, seed=seed,
                edges_time=int(a_g.sum()), edges_time_re=int(m_g.sum()),
                same_time=same_g,
                edges_spec=int(a_p.sum()), edges_spec_re=int(m_p.sum()),
                same_spec=same_p,
            ))
            log(f"[sb={sb} seed={seed}] time: {int(a_g.sum())}/{int(m_g.sum())} equal={same_g} | "
                f"spectral: {int(a_p.sum())}/{int(m_p.sum())} equal={same_p}")
            if not same_g:
                diff = np.argwhere(a_g != m_g)
                log(f"    time differs at {diff.tolist()[:6]}")
            if not same_p:
                diff = np.argwhere(a_p != m_p)
                log(f"    spectral differs at {diff.tolist()[:6]}")

    summary = dict(
        configuration=dict(N=N, L=L, C=C, sb=SB, seeds=len(SEEDS),
                           prob_edge=PEDGE, lag=LAG, tau_c=TAUC, window=WIN,
                           stride=1, max_lags=10, alpha=0.05),
        n_rows=len(rows),
        same_time=int(sum(r["same_time"] for r in rows)),
        same_spec=int(sum(r["same_spec"] for r in rows)),
        rows=rows,
    )
    with open(os.path.join(paths.RESULTS, "e5_equiv.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    log(f"\nresult: time-domain masks identical {summary['same_time']}/{len(rows)}, "
        f"spectral masks identical {summary['same_spec']}/{len(rows)}")


if __name__ == "__main__":
    main()
    _fh.close()
