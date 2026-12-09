# -*- coding: utf-8 -*-
"""E8 extension: channel responses over twelve realizations, with the spread.

The table this feeds said "20 edges per cell, one realization". It was neither:
run_response.py pools SEEDS = range(4), so 20 is four realizations merged. This
run keeps the per-(seed, edge) records so the spread across realizations can be
reported, and extends the pool from 4 to 12 seeds -- the same pool the N=5 grid
uses.

It also recomputes the four-seed subset, so the published numbers can be checked
against the wider pool without rerunning anything.

ou_process_dual is copied verbatim from run_response.py (the arithmetic must stay
bit-identical to the released generator; do not "clean it up").

Output: 05_results/e8_response_12seed.json, flushed per cell.
"""
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

import paths  # noqa: E402
paths.add_import_paths(here=_HERE)

import colorednoise as cn  # noqa: E402
from featlib import extract  # noqa: E402

OUT = paths.RESULTS
LOG = paths.log_path("e8_response_12seed.log")
_fh = open(LOG, "w", encoding="utf-8")


def log(m):
    _fh.write(str(m) + "\n")
    _fh.flush()


def ou_process_dual(n_vars, length, prob_edge, lag, causal_strength,
                    σ_g=0.5, σ_b=0.0, tau_c=1 / 0.7, noise_exponent=2,
                    decay_exponent=1, causal_exponent=1, dt=0.01,
                    stationary=True, seed=0):
    """verbatim from run_response.py -- same arithmetic as the released generator."""
    np.random.seed(seed)
    causal_matrix = np.triu((np.random.rand(n_vars, n_vars) < prob_edge).astype(int), k=1)
    strength = causal_strength * causal_matrix
    lag_matrix = lag * causal_matrix

    ou = np.ones((n_vars, length))
    if not stationary:
        ou *= 100

    η = np.random.normal(loc=0, scale=σ_g, size=(n_vars, length))
    # A distinct state per variable, matching the release package (trap 4 there):
    # the reference draws the coloured series once per variable, so sharing one
    # state across all of them suppresses the coloured effect by an order of
    # magnitude. Only seed+7+i reproduces Table S4.
    η += np.asarray([cn.powerlaw_psd_gaussian(noise_exponent, length,
                                              random_state=seed + 7 + i)
                     for i in range(n_vars)]) * σ_b

    for l in range(1, length):
        decay_term = (-np.sign(ou[:, l - 1])
                      * np.power(np.abs(ou[:, l - 1]), decay_exponent) / tau_c)
        ou[:, l] = ou[:, l - 1] + dt * decay_term + np.sqrt(dt) * η[:, l]

    added = np.zeros_like(ou)
    for i, j in zip(*np.where(causal_matrix == 1)):
        li = lag_matrix[i, j]
        if 0 < li < length:
            term = (strength[i, j] * np.sign(ou[i, :-li])
                    * np.power(np.abs(ou[i, :-li]), causal_exponent))
            ou[j, li:] += term
            added[j, li:] += term
    inj = ou
    clean = ou - added

    sl = slice(n_vars * lag, None)
    clean = clean[:, sl]
    inj = inj[:, sl]
    clean = (clean.T / clean[:, 0]).T
    inj = (inj.T / inj[:, 0]).T
    return dict(clean=clean, inj=inj, causal_matrix=causal_matrix,
                strength=strength, lag_matrix=lag_matrix)


def main():
    from data.ou_process import ou_process

    N, L, LAG, WIN, STRIDE = 5, 5000, 5, 50, 1
    Cs = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0]
    SB = [0.0, 1.0]
    SEEDS = range(12)

    # equivalence check against the released generator (sigma_b = 0 only)
    n_seed = 10000
    np.random.seed(n_seed)
    ref = ou_process(n_vars=N, length=L, prob_edge=0.5, lag=LAG,
                     causal_strength=0.3, post_causality=True,
                     σ_g=1.0, σ_b=0.0, tau_c=5.0, stationary=True)
    mine = ou_process_dual(N, L, 0.5, LAG, 0.3, σ_g=1.0, σ_b=0.0, tau_c=5.0,
                           seed=n_seed)
    maxdiff = float(np.max(np.abs(ref["process"] - mine["inj"])))
    ok_mat = np.array_equal(ref["causal_matrix"], mine["causal_matrix"])
    log(f"equivalence (sigma_b=0): max|diff|={maxdiff:.3e} matrix={ok_mat}")
    if not (maxdiff < 1e-12 and ok_mat):
        log("ABORT: reimplementation diverges from the released generator")
        return

    detail = []          # one record per (cell, seed, edge)
    fh = open(os.path.join(OUT, "e8_rows12.jsonl"), "w", encoding="utf-8")
    t0 = time.time()
    for C in Cs:
        for sb in SB:
            for seed in SEEDS:
                d = ou_process_dual(N, L, 0.5, LAG, C, σ_g=1.0, σ_b=sb,
                                    tau_c=5.0, seed=10000 + seed)
                fa = [extract(d["inj"][j], WIN, STRIDE) for j in range(N)]
                fc = [extract(d["clean"][j], WIN, STRIDE) for j in range(N)]
                ii, jj = np.where(d["causal_matrix"] == 1)
                for _i, j in zip(ii, jj):
                    da = float(np.mean(fa[j]["a"] - fc[j]["a"]))
                    dl = float(np.mean(fa[j]["lam"] - fc[j]["lam"]))
                    sa = float(np.median(fa[j]["se_a"]))
                    sl = float(np.median(fa[j]["se_lam"]))
                    rec = dict(C=C, sb=sb, seed=seed, src=int(_i), dst=int(j),
                               da=abs(da), dl=abs(dl), sa=sa, sl=sl)
                    detail.append(rec)
                    fh.write(json.dumps(rec) + "\n")
                fh.flush()
            log(f"C={C} sb={sb} done ({time.time() - t0:.0f}s)")

    # ---- summarise: 12-seed pool and the 4-seed subset that was published ----
    def summary(pool):
        out = {}
        for C in Cs:
            for sb in SB:
                s = [r for r in detail if r["C"] == C and r["sb"] == sb
                     and r["seed"] in pool]
                if not s:
                    continue
                da = np.array([r["da"] for r in s])
                dl = np.array([r["dl"] for r in s])
                sa = float(np.mean([r["sa"] for r in s]))
                sl = float(np.mean([r["sl"] for r in s]))
                # per-realization means, for the spread
                per = {}
                for seed in pool:
                    ss = [r for r in s if r["seed"] == seed]
                    if ss:
                        per[seed] = (float(np.mean([r["da"] for r in ss])),
                                     float(np.mean([r["dl"] for r in ss])))
                pda = np.array([v[0] for v in per.values()])
                out[f"C={C}_sb={sb}"] = dict(
                    n_edge=len(s), n_real=len(per),
                    da=float(da.mean()), dl=float(dl.mean()),
                    sa=sa, sl=sl,
                    snr_a=float(da.mean()) / sa if sa else float("nan"),
                    snr_l=float(dl.mean()) / sl if sl else float("nan"),
                    sd_da=float(pda.std(ddof=1)) if len(pda) > 1 else float("nan"),
                    per_real=[float(x) for x in pda])
        return out

    full = summary(range(12))
    four = summary(range(4))

    log(f"\n{'C':>5} {'sb':>4} {'edges':>6} {'da':>8} {'dl':>9} {'sd(da)':>8} "
        f"{'ratio':>6} {'snr_a':>7} {'snr_l':>7}")
    for k in full:
        m = full[k]
        log(f"{m['da']:>0.0f} {m['sb'] if 'sb' in m else ''}" if False else
            f"{k:>14} {m['n_edge']:>6} {m['da']:>8.4f} {m['dl']:>9.5f} "
            f"{m['sd_da']:>8.4f} {m['da'] / m['dl']:>6.1f} "
            f"{m['snr_a']:>7.2f} {m['snr_l']:>7.3f}")

    with open(os.path.join(OUT, "e8_response_12seed.json"), "w", encoding="utf-8") as f:
        json.dump(dict(pool12=full, pool4=four, seeds=12), f, indent=2,
                  ensure_ascii=False)
    log("\nwritten -> 05_results/e8_response_12seed.json")


if __name__ == "__main__":
    main()
    _fh.close()
