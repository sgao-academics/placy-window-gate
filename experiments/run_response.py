"""Mechanism: does additive coupling write into the intercept or into the slope?

Why an exact counterfactual is available
----------------------------------------
With post-hoc injection the generator adds the coupling after the noise process is
realized:

    ou[j, lag:] += C * sign(ou[i, :-lag]) * |ou[i, :-lag]|^1

so y_injected = y_clean + C * x_i(t - lag), and the only subsequent operation is a
common per-row rescaling. Keeping both the pre- and post-injection array inside one
generation pass therefore gives an element-wise exact counterfactual: no
resampling, no noise.

Method
------
Replicate the arithmetic of ``ou_process`` (and assert against the reference output,
aborting on any mismatch), returning ``clean`` and ``inj``. For every true edge
(i -> j), compute (a, lambda) on all sliding windows of both series and take

    da = mean_w( a_inj - a_clean )        intercept response
    dl = mean_w( lambda_inj - lambda_clean )   slope response

then normalize by the per-window OLS standard errors sigma_a and sigma_lambda:

    response-to-noise ratio = |delta| / sigma

That ratio is the direct measure of "can this channel be seen at all", which is
closer to the mechanism than a separability index.

Three implementation traps, all of which produced wrong numbers before being fixed
-----------------------------------------------------------------------------------
1. The global numpy random stream must be used. ``colorednoise`` draws from
   ``np.random`` internally; handing it an independent ``RandomState`` makes the two
   streams diverge from the first draw and the replication cannot match.
2. The injection must be applied in place, in upper-triangular order. An edge
   written later can read a source column that an earlier edge has already
   modified. Taking a snapshot before the loop diverges from the reference.
3. With a colored component present the reference generator cannot be reproduced
   from a fixed numpy seed at all, because ``colorednoise`` is called with
   ``random_state=None`` and then seeds itself from operating-system entropy.
   This script passes an explicit ``random_state``, which is what makes the runs
   here reproducible, and it verifies element-wise equality only at sigma_b = 0,
   the one regime where equality is definable (the colored term is multiplied by
   zero there, so its value cannot matter).
4. One state per variable, not one state for all of them.  The reference draws the
   colored series once per variable, so the calls are independent; reusing a single
   state makes all five variables share one colored series, which suppresses the
   intercept response under colored noise by more than an order of magnitude and is
   not the process the paper describes.
"""
import json
import os
import sys

import numpy as np

# Running `python experiments/run_response.py` puts experiments/ on sys.path, not the
# package root, so `import paths` would fail.  One line keeps the documented
# invocation working without PYTHONPATH.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths  # noqa: E402

paths.add_import_paths(os.path.dirname(os.path.abspath(__file__)))

import colorednoise as cn  # noqa: E402
from featlib import extract  # noqa: E402

LOG = paths.log_path("run_response.log")
_fh = open(LOG, "w", encoding="utf-8")


def log(m):
    _fh.write(str(m) + "\n")
    _fh.flush()


def ou_process_dual(n_vars, length, prob_edge, lag, causal_strength,
                    σ_g=0.5, σ_b=0.0, tau_c=1 / 0.7, noise_exponent=2,
                    decay_exponent=1, causal_exponent=1, dt=0.01,
                    stationary=True, seed=0):
    """Replicate ``ou_process(post_causality=True)`` and return both trajectories.

    Uses the global numpy stream and the same draw order as the reference, and
    passes an explicit ``random_state`` to colorednoise (see trap 3 above).
    """
    np.random.seed(seed)
    causal_matrix = np.triu((np.random.rand(n_vars, n_vars) < prob_edge).astype(int), k=1)
    strength = causal_strength * causal_matrix
    lag_matrix = lag * causal_matrix

    ou = np.ones((n_vars, length))
    if not stationary:
        ou *= 100

    η = np.random.normal(loc=0, scale=σ_g, size=(n_vars, length))
    # A distinct state per variable.  The reference call passes random_state=None and
    # therefore gets an independent draw for each of the n_vars calls; reusing one
    # state for all of them would hand every variable the same colored series, which
    # is not the reference process.
    η += np.asarray([cn.powerlaw_psd_gaussian(noise_exponent, length,
                                              random_state=seed + 7 + i)
                     for i in range(n_vars)]) * σ_b

    for l in range(1, length):
        decay_term = (-np.sign(ou[:, l - 1])
                      * np.power(np.abs(ou[:, l - 1]), decay_exponent) / tau_c)
        ou[:, l] = ou[:, l - 1] + dt * decay_term + np.sqrt(dt) * η[:, l]

    # In-place accumulation, upper-triangular order, with the increment recorded
    # so that the counterfactual can be reconstructed (see trap 2 above).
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
    SEEDS = range(4)

    # ---- equivalence check, only possible at sigma_b = 0 ----
    n_seed = 10000
    np.random.seed(n_seed)
    ref = ou_process(n_vars=N, length=L, prob_edge=0.5, lag=LAG,
                     causal_strength=0.3, post_causality=True,
                     σ_g=1.0, σ_b=0.0, tau_c=5.0, stationary=True)
    mine = ou_process_dual(N, L, 0.5, LAG, 0.3, σ_g=1.0, σ_b=0.0, tau_c=5.0,
                           seed=n_seed)
    maxdiff = float(np.max(np.abs(ref["process"] - mine["inj"])))
    ok_mat = np.array_equal(ref["causal_matrix"], mine["causal_matrix"])
    log(f"replication equality (sigma_b=0): max|delta|={maxdiff:.3e}  "
        f"causal_matrix equal={ok_mat}")
    if not (maxdiff < 1e-12 and ok_mat):
        log("ABORT: replication does not match the reference; numbers would be invalid")
        return
    log("note: with sigma_b>0 the reference generator depends on operating-system "
        "entropy; this script fixes colorednoise's random_state explicitly.")

    log(f"\n{'C':>5} {'sb':>4} {'n_edge':>6} {'da':>8} {'dlam':>8} "
        f"{'sig_a':>7} {'sig_lam':>7} {'SNR_a':>7} {'SNR_lam':>7} {'ratio':>6}")
    out = []
    for C in Cs:
        for sb in SB:
            rows = []
            for seed in SEEDS:
                d = ou_process_dual(N, L, 0.5, LAG, C, σ_g=1.0, σ_b=sb,
                                    tau_c=5.0, seed=10000 + seed)
                # extract takes a 1-D series, so call it per variable
                fa = [extract(d["inj"][j], WIN, STRIDE) for j in range(N)]
                fc = [extract(d["clean"][j], WIN, STRIDE) for j in range(N)]
                ii, jj = np.where(d["causal_matrix"] == 1)
                for _i, j in zip(ii, jj):
                    da = float(np.mean(fa[j]["a"] - fc[j]["a"]))
                    dl = float(np.mean(fa[j]["lam"] - fc[j]["lam"]))
                    sa = float(np.median(fa[j]["se_a"]))
                    sl = float(np.median(fa[j]["se_lam"]))
                    rows.append((abs(da), abs(dl), sa, sl))
            a = np.array(rows)
            m = dict(C=C, sb=sb, n_edge=len(rows),
                     da=float(a[:, 0].mean()), dl=float(a[:, 1].mean()),
                     sa=float(a[:, 2].mean()), sl=float(a[:, 3].mean()))
            m["snr_a"] = m["da"] / m["sa"]
            m["snr_l"] = m["dl"] / m["sl"]
            out.append(m)
            ratio = m["snr_a"] / m["snr_l"] if m["snr_l"] else float("nan")
            log(f"{C:>5} {sb:>4} {m['n_edge']:>6} {m['da']:>8.5f} "
                f"{m['dl']:>8.5f} {m['sa']:>7.4f} {m['sl']:>7.4f} "
                f"{m['snr_a']:>7.3f} {m['snr_l']:>7.4f} {ratio:>6.2f}")

    with open(f"{paths.RESULTS}/e8_response.json", "w", encoding="utf-8") as f:
        json.dump(dict(rows=out), f, indent=2, ensure_ascii=False)
    log(f"\nwritten -> {paths.RESULTS}/e8_response.json")


if __name__ == "__main__":
    main()
    _fh.close()
