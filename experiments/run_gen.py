"""Outside the released generator: multiplicative coupling, longer lags, stronger
non-stationarity, and two noise exponents.

Sec. VII of the paper admits that every synthetic result comes from one generator
family (discretized OU, additive injection, lag 5, shared exponent 2, sigma_b in
{0, 1}) and says the boundary can move for multiplicative coupling, longer lags,
stronger non-stationarity or two different exponents.  This driver measures the
phase diagram under each of those choices with the released decision functions
(``granger`` / ``PLACy``, threshold hard-wired at 0.05), so the phase diagram is the
same quantity as Table I of the paper, on a different generator.

Regimes
-------
  mult      injection="multiplicative":  x_j(t) <- x_j(t) (1 + C g(x_i(t - tau)))
  multU     the same with the source factor divided by its own sd (unit-free C)
  lag10     tau = 10 (the VAR order; the reference lag is 5)
  lag20     tau = 20 (beyond the VAR order 10)
  sb2       sigma_b = 2: the colored component at twice the reference scale
  beta3     noise exponent 3 (1/f^3) instead of 2 (1/f^2), colored only
  betamix   per-variable exponents [1, 2, 1, 2, 1] instead of a shared 2

Everything else stays at the reference configuration (N=5, L=5000, prob_edge=0.5,
tau_c=5, sigma_g=1, window 50, stride 1, max_lags 10, 12 seeds, additive post-hoc
injection).  ``oup_alt.py`` is the released generator with the switches added; at
the reference setting it is bit-identical to ``oup_det`` (asserted below).

Output: ``results/e10_gen.jsonl`` (per-seed rows, appended, resumable) and
``results/e10_gen.json`` (per-cell and crossing summary), ``logs/run_gen.log``.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths  # noqa: E402

paths.add_import_paths(os.path.dirname(os.path.abspath(__file__)))

LOG = paths.log_path("run_gen.log")
_fh = open(LOG, "w", encoding="utf-8")


def log(m):
    _fh.write(str(m) + "\n")
    _fh.flush()


N, L, TAUC, PEDGE, POST, WIN = 5, 5000, 5.0, 0.5, True, 50
C_L = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0]
SEEDS = range(12)
N_OFF = N * (N - 1)

# name, generator overrides, sigma_b values
REGIMES = [
    ("mult",    dict(injection="multiplicative"),          [0.0, 1.0]),
    ("multU",   dict(injection="multiplicative_unit"),      [0.0, 1.0]),
    ("lag10",   dict(lag=10),                              [0.0, 1.0]),
    ("lag20",   dict(lag=20),                              [0.0, 1.0]),
    ("sb2",     dict(),                                     [2.0]),
    ("beta3",   dict(noise_exponent=3),                     [1.0]),
    ("betamix", dict(noise_exponents=[1, 2, 1, 2, 1]),      [1.0]),
]


def metrics(pred, true):
    n = true.shape[0]
    off = ~np.eye(n, dtype=bool)
    p, t = pred[off].astype(int), true[off].astype(int)
    tp = int(((p == 1) & (t == 1)).sum()); fp = int(((p == 1) & (t == 0)).sum())
    fn = int(((p == 0) & (t == 1)).sum()); tn = int(((p == 0) & (t == 0)).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else float("nan")
    tpr = tp / (tp + fn) if (tp + fn) else float("nan")
    return dict(f1=f1, tnr=tnr, tpr=tpr, tp=tp, fp=fp, fn=fn, tn=tn)


def zero_crossing(xs, ys):
    for i in range(len(xs) - 1):
        if ys[i] < 0 <= ys[i + 1]:
            x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
            return x0 + (0 - y0) * (x1 - x0) / (y1 - y0) if y1 != y0 else x0
    return float("nan")


def rule(det_s, det_t):
    return det_s >= 1.0 / N and det_t > det_s


def main():
    from oup_det import ou_process_det
    from oup_alt import ou_process_alt
    from causal_discovery.granger import granger
    from causal_discovery.placy import PLACy

    # --- the alt module must reduce to the released generator at the reference point
    np.random.seed(10000)
    a = ou_process_det(n_vars=N, length=L, prob_edge=PEDGE, lag=5, causal_strength=0.5,
                       post_causality=POST, σ_g=1.0, σ_b=1.0, tau_c=TAUC,
                       stationary=True, rng_seed=10000)["process"]
    np.random.seed(10000)
    b = ou_process_alt(n_vars=N, length=L, prob_edge=PEDGE, lag=5, causal_strength=0.5,
                       post_causality=POST, σ_g=1.0, σ_b=1.0, tau_c=TAUC,
                       stationary=True, rng_seed=10000)["process"]
    dmax = float(np.max(np.abs(a - b)))
    log(f"alt vs released generator, max |diff| = {dmax}")
    assert dmax == 0.0

    jsonl = os.path.join(paths.RESULTS, "e10_gen.jsonl")
    done = set()
    if os.path.exists(jsonl):
        with open(jsonl, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["regime"], r["C"], r["sb"], r["seed"]))
    rows = []
    if os.path.exists(jsonl):
        with open(jsonl, encoding="utf-8") as f:
            rows = [json.loads(x) for x in f if x.strip()]
    fh = open(jsonl, "a", encoding="utf-8")

    t0 = time.time()
    for regime, over, sbs in REGIMES:
        kw = dict(over)
        lag = kw.pop("lag", 5)
        for sb in sbs:
            for C in C_L:
                for seed in SEEDS:
                    key = (regime, C, sb, seed)
                    if key in done:
                        continue
                    np.random.seed(10000 + seed)
                    d = ou_process_alt(n_vars=N, length=L, prob_edge=PEDGE, lag=lag,
                                       causal_strength=C, post_causality=POST,
                                       σ_g=1.0, σ_b=sb, tau_c=TAUC,
                                       stationary=True, rng_seed=10000 + seed, **kw)
                    proc, truth = d["process"], d["causal_matrix"]
                    if not np.all(np.isfinite(proc)) or np.max(np.abs(proc)) > 1e6:
                        log(f"WARNING non-finite or exploding series {key}")
                    cm_t = granger(proc, max_lags=10)
                    cm_s = PLACy(proc, max_lags=10, window_length=WIN, stride=1)
                    mt, ms = metrics(cm_t, truth), metrics(cm_s, truth)
                    row = dict(regime=regime, C=C, sb=sb, seed=seed,
                               n_edges=int(truth.sum()),
                               f1_raw=mt["f1"], f1_P=ms["f1"],
                               tpr_raw=mt["tpr"], tpr_P=ms["tpr"],
                               tnr_raw=mt["tnr"], tnr_P=ms["tnr"],
                               det_raw=(mt["tp"] + mt["fp"]) / N_OFF,
                               det_P=(ms["tp"] + ms["fp"]) / N_OFF,
                               sd_max=float(np.max(proc.std(axis=1))))
                    rows.append(row)
                    done.add(key)
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                log(f"{regime} sb={sb} C={C} done ({time.time() - t0:.0f}s)")
    fh.close()

    # --- summary
    by = {}
    for r in rows:
        by.setdefault((r["regime"], r["sb"]), {}).setdefault(r["C"], []).append(r)

    regimes_out = []
    for regime, _, sbs in REGIMES:
        for sb in sbs:
            cells = by[(regime, sb)]
            cell_out = []
            good = 0
            for C in sorted(cells):
                s = cells[C]
                f_t = float(np.mean([r["f1_raw"] for r in s]))
                f_s = float(np.mean([r["f1_P"] for r in s]))
                d_t = float(np.mean([r["det_raw"] for r in s]))
                d_s = float(np.mean([r["det_P"] for r in s]))
                use_s = rule(d_s, d_t)
                if bool(use_s) == (f_s > f_t):
                    good += 1
                cell_out.append(dict(C=C, f1_t=f_t, f1_s=f_s, det_t=d_t, det_s=d_s,
                                     use_s=bool(use_s)))
            Cs = [c["C"] for c in cell_out]
            ys = [c["f1_s"] - c["f1_t"] for c in cell_out]
            regimes_out.append(dict(regime=regime, sb=sb, cells=cell_out,
                                    crossing=zero_crossing(Cs, ys),
                                    gate_right=good, n_cells=len(Cs)))

    log("\n=== crossing per regime ===")
    for g in regimes_out:
        log(f"{g['regime']:>8} sb={g['sb']:<3} crossing={g['crossing']:.3f} "
            f"gate {g['gate_right']}/{g['n_cells']}")

    with open(os.path.join(paths.RESULTS, "e10_gen.json"), "w", encoding="utf-8") as f:
        json.dump(dict(configuration=dict(N=N, L=L, prob_edge=PEDGE, tau_c=TAUC,
                                          sigma_g=1.0, window=WIN, stride=1,
                                          max_lags=10, seeds=len(SEEDS)),
                       regimes=regimes_out), f, indent=1)
    log(f"written -> results/e10_gen.json ({len(rows)} rows)")


if __name__ == "__main__":
    main()
    _fh.close()
