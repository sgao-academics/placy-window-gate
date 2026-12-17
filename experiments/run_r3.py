"""R3 probes: the directions a reviewer asked about that the paper had not probed.

This driver runs the same 16-cell phase diagram (8 coupling strengths x 2 noise
levels, 12 seeds unless stated) under one change at a time.  Every regime uses the
released decision functions (``granger`` / ``PLACy``, threshold 0.05 inside).

Regimes
-------
  break_on   coupling switched on at t = L/2 (structural break 0 -> C)
  break_off  coupling switched off at t = L/2 (C -> 0)
  drift1     linear trend of slope 1 * sd(x_j) added to every variable
  drift2     the same with 2 * sd(x_j)
  rw1        unit-root (random-walk) component of sd(x_j) added to every variable
  cext       reference generator at C in {0.02, 1.5, 2.0}: the two ends of the grid
  tanh       additive injection with a saturating source function g(x) = tanh(x)
  sign_mult  multiplicative injection with a thresholded source g(x) = sgn(x)
  sq_add     additive injection with a quadratic source g(x) = x^2
             (the multiplicative quadratic form x_j <- x_j (1 + C x_i^2) was
             tried first and exploded to 1e19 within a few lags along a chain;
             it is not a usable generator and is not reported)
  var2       coupled AR(2)/VAR(2) family (gen_family.var2_process)
  fft        spectrum-first Gaussian family (gen_family.fft_process)
  ring       truth graph = directed ring, N = 5 (5 edges of 20, density 0.25)
  chain      truth graph = chain 1->2->3->4->5 (4 edges)
  dense      reference generator, C in {0.3,...,0.6}, seeds 12..39 (to 40 seeds)
  n20_dag    N = 20, random DAG, C in {0.2, 0.4, 0.6} x both colours
  n20_ring   N = 20, directed ring, C in {0.2, 0.4, 0.6} x both colours

Output: ``results/e11_rows.jsonl`` (per-seed rows, appended, resumable),
``results/e11_r3.json`` (per-cell and crossing summary), ``logs/run_r3.log``.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths  # noqa: E402

paths.add_import_paths(os.path.dirname(os.path.abspath(__file__)))

from oup_alt import ou_process_alt  # noqa: E402
from oup_det import ou_process_det  # noqa: E402
from gen_family import var2_process, fft_process  # noqa: E402

C8 = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0]
SB2 = [0.0, 1.0]

# name -> spec; C/sb/seeds default to the reference grid
REGIMES = {
    "break_on":  dict(kind="ou", over=dict(break_mode="on")),
    "break_off": dict(kind="ou", over=dict(break_mode="off")),
    "drift1":    dict(kind="ou", over=dict(drift=1.0)),
    "drift2":    dict(kind="ou", over=dict(drift=2.0)),
    "rw1":       dict(kind="ou", over=dict(rw=1.0)),
    "cext":      dict(kind="ou", over=dict(), C=[0.02, 1.5, 2.0]),
    "tanh":      dict(kind="ou", over=dict(g_shape="tanh")),
    "sign_mult": dict(kind="ou", over=dict(injection="multiplicative", g_shape="sign")),
    "sq_add":    dict(kind="ou", over=dict(g_shape="square")),
    "var2":      dict(kind="var2", over=dict()),
    "fft":       dict(kind="fft", over=dict()),
    "ring":      dict(kind="ou", over=dict(topology="ring")),
    "chain":     dict(kind="ou", over=dict(topology="chain")),
    "dense":     dict(kind="ou", over=dict(), C=[0.3, 0.4, 0.5, 0.6],
                      seeds=list(range(12, 40))),
    "n20_dag":   dict(kind="ou", over=dict(topology="dag"), N=20,
                      C=[0.2, 0.4, 0.6]),
    "n20_ring":  dict(kind="ou", over=dict(topology="ring"), N=20,
                      C=[0.2, 0.4, 0.6]),
}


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


def job_for(regime, seed_list=None, C_list=None, sb_list=None):
    spec = REGIMES[regime]
    cs = C_list or spec.get("C", C8)
    sbs = sb_list or spec.get("sb", SB2)
    ss = seed_list if seed_list is not None else spec.get("seeds", list(range(12)))
    return [(regime, C, sb, s) for C in cs for sb in sbs for s in ss]


def run_one(job):
    """One (regime, C, sb, seed): generate, test both branches, score."""
    from causal_discovery.granger import granger
    from causal_discovery.placy import PLACy

    regime, C, sb, seed = job
    spec = REGIMES[regime]
    N = spec.get("N", 5)
    L = spec.get("L", 5000)
    over = dict(spec.get("over", {}))
    kind = spec["kind"]
    np.random.seed(10000 + seed)
    if kind == "ou":
        lag = over.pop("lag", 5)
        d = ou_process_alt(n_vars=N, length=L, prob_edge=0.5, lag=lag,
                           causal_strength=C, post_causality=True, σ_g=1.0,
                           σ_b=sb, tau_c=5.0, stationary=True,
                           rng_seed=10000 + seed, **over)
    elif kind == "var2":
        d = var2_process(n_vars=N, length=L, prob_edge=0.5, lag=5,
                         causal_strength=C, σ_g=1.0, σ_b=sb,
                         rng_seed=10000 + seed, **over)
    elif kind == "fft":
        d = fft_process(n_vars=N, length=L, prob_edge=0.5, lag=5,
                        causal_strength=C, σ_g=1.0, σ_b=sb,
                        rng_seed=10000 + seed, **over)
    else:
        raise ValueError(kind)
    proc, truth = d["process"], d["causal_matrix"]
    finite = bool(np.all(np.isfinite(proc)))
    sd_max = float(np.max(np.abs(proc)))
    cm_t = granger(proc, max_lags=10)
    cm_s = PLACy(proc, max_lags=10, window_length=50, stride=1)
    mt, ms = metrics(cm_t, truth), metrics(cm_s, truth)
    n_off = N * (N - 1)
    return dict(regime=regime, C=C, sb=sb, seed=seed, N=N, n_edges=int(truth.sum()),
                f1_raw=mt["f1"], f1_P=ms["f1"],
                tpr_raw=mt["tpr"], tpr_P=ms["tpr"],
                tnr_raw=mt["tnr"], tnr_P=ms["tnr"],
                det_raw=(mt["tp"] + mt["fp"]) / n_off,
                det_P=(ms["tp"] + ms["fp"]) / n_off,
                sd_max=sd_max, finite=finite)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes", default="all")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only first N jobs (smoke)")
    args = ap.parse_args()

    log = open(paths.log_path("run_r3.log"), "a", encoding="utf-8")

    def say(m):
        log.write(str(m) + "\n")
        log.flush()
        print(m, flush=True)

    # the alt module must reduce to the released generator at the reference point
    np.random.seed(10000)
    a = ou_process_det(n_vars=5, length=5000, prob_edge=0.5, lag=5,
                       causal_strength=0.5, post_causality=True, σ_g=1.0, σ_b=1.0,
                       tau_c=5.0, stationary=True, rng_seed=10000)["process"]
    np.random.seed(10000)
    b = ou_process_alt(n_vars=5, length=5000, prob_edge=0.5, lag=5,
                       causal_strength=0.5, post_causality=True, σ_g=1.0, σ_b=1.0,
                       tau_c=5.0, stationary=True, rng_seed=10000)["process"]
    dmax = float(np.max(np.abs(a - b)))
    say(f"alt vs released generator, max |diff| = {dmax}")
    assert dmax == 0.0

    names = list(REGIMES) if args.regimes == "all" else args.regimes.split(",")
    jsonl = os.path.join(paths.RESULTS, "e11_rows.jsonl")
    done = set()
    rows = []
    if os.path.exists(jsonl):
        with open(jsonl, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["regime"], r["C"], r["sb"], r["seed"]))
                    rows.append(r)
    jobs = [j for nm in names for j in job_for(nm)
            if (j[0], j[1], j[2], j[3]) not in done]
    if args.limit:
        jobs = jobs[:args.limit]
    say(f"regimes={names} pending jobs={len(jobs)} workers={args.workers}")

    from concurrent.futures import ProcessPoolExecutor, as_completed

    t0 = time.time()
    fh = open(jsonl, "a", encoding="utf-8")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, j): j for j in jobs}
        for k, fut in enumerate(as_completed(futs), 1):
            j = futs[fut]
            try:
                r = fut.result()
            except Exception as e:  # keep going, log the failure
                say(f"FAILED {j}: {type(e).__name__}: {e}")
                continue
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            rows.append(r)
            if k % 25 == 0 or k == len(jobs):
                say(f"  {k}/{len(jobs)} done ({time.time() - t0:.0f}s) last={j}")
    fh.close()

    # ---- summary (per regime, sb): cells, crossing, gate ----
    by = {}
    for r in rows:
        by.setdefault((r["regime"], r["sb"]), {}).setdefault(r["C"], []).append(r)
    out = []
    for (regime, sb), cells in sorted(by.items()):
        N = cells[next(iter(cells))][0]["N"]
        cell_out = []
        good = 0
        for C in sorted(cells):
            s = cells[C]
            f_t = float(np.mean([r["f1_raw"] for r in s]))
            f_s = float(np.mean([r["f1_P"] for r in s]))
            d_t = float(np.mean([r["det_raw"] for r in s]))
            d_s = float(np.mean([r["det_P"] for r in s]))
            use_s = bool(d_s >= 1.0 / N and d_t > d_s)
            if use_s == (f_s > f_t):
                good += 1
            cell_out.append(dict(C=C, n=len(s), f1_t=f_t, f1_s=f_s,
                                 det_t=d_t, det_s=d_s, use_s=use_s))
        Cs = [c["C"] for c in cell_out]
        ys = [c["f1_s"] - c["f1_t"] for c in cell_out]
        out.append(dict(regime=regime, sb=sb, N=N, cells=cell_out,
                        crossing=zero_crossing(Cs, ys) if len(Cs) > 1 else float("nan"),
                        gate_right=good, n_cells=len(Cs)))
    say("\n=== crossing per regime ===")
    for g in out:
        say(f"{g['regime']:>10} sb={g['sb']:<3} crossing={g['crossing']:.3f} "
            f"gate {g['gate_right']}/{g['n_cells']}")
    with open(os.path.join(paths.RESULTS, "e11_r3.json"), "w", encoding="utf-8") as f:
        json.dump(dict(configuration=dict(N=5, L=5000, prob_edge=0.5, tau_c=5.0,
                                          sigma_g=1.0, window=50, stride=1,
                                          max_lags=10),
                       regimes=out), f, indent=1)
    say(f"written -> results/e11_r3.json ({len(rows)} rows)")
    log.close()


if __name__ == "__main__":
    main()
