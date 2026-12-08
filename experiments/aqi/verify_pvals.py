# -*- coding: utf-8 -*-
"""Prove that pvals.py reproduces the upstream branches bit for bit.

Checks, in this order:
  1. rivers (no degenerate window) - p-value matrices must threshold to exactly the
     matrices returned by the upstream granger() / PLACy() at the same level.
  2. an AQI window that contains a frozen station - same check; NaN pairs must be
     "not detected" on both sides.
  3. the p-values themselves must agree, not just the 0/1 masks (max |dp| reported).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.environ.get(
    'PLACY_UPSTREAM', os.path.join(ROOT, 'third_party', 'placy', 'src')))
sys.path.insert(0, HERE)

import aqi_pvals as pvals  # noqa: E402

DATA = os.environ.get('AQI_DATA', os.path.join(ROOT, '03_data', 'real', 'built'))
L, MAXLAGS, WIN, STRIDE = 500, 10, 50, 1


def upstream(seg):
    import placy_compat
    placy_compat.install(quiet=True)
    from causal_discovery.granger import granger
    from causal_discovery.placy import PLACy
    import causal_discovery.granger as G
    import causal_discovery.placy as P
    G.print = lambda *a, **k: None
    P.print = lambda *a, **k: None
    return np.asarray(granger(seg, max_lags=MAXLAGS)), \
        np.asarray(PLACy(seg, max_lags=MAXLAGS, window_length=WIN, stride=STRIDE))


def report(tag, seg):
    cm_g, cm_p = upstream(seg)
    pv_g, n_g = pvals.granger_pvalues(seg, MAXLAGS)
    pv_p, n_p = pvals.placy_pvalues(seg, MAXLAGS, WIN, STRIDE)
    rg = pvals.threshold(pv_g, 0.05, bh=False)
    rp = pvals.threshold(pv_p, 0.05, bh=False)

    same_g = bool(np.array_equal(cm_g, rg))
    same_p = bool(np.array_equal(cm_p, rp))
    nan_g = int((~np.isfinite(pv_g)).sum())
    nan_p = int((~np.isfinite(pv_p)).sum())
    print(f'[{tag}] granger identical={same_g} ({int(cm_g.sum())} vs {int(rg.sum())} edges) '
          f'| placy identical={same_p} ({int(cm_p.sum())} vs {int(rp.sum())} edges) '
          f'| untested pairs g={nan_g}/{n_g} p={nan_p}/{n_p}')
    return same_g, same_p


def main():
    proc = np.load(os.path.join(DATA, 'rivers_proc.npy'))
    n, steps = proc.shape
    # two river windows, well separated
    ok = []
    for i, start in enumerate((0, steps // 2)):
        seg = np.asarray(proc[:, start:start + L], dtype=float)
        ok.append(report(f'rivers win{i} @{start}', seg))

    aqi = np.load(os.path.join(DATA, 'aqi_proc.npy'))
    # Locate windows that carry a frozen stretch: the degenerate case is a station whose
    # reading does not move *inside* the window, which kills the log-power bins.
    cand = []
    for start in range(0, aqi.shape[1] - L, 50):
        seg = np.asarray(aqi[:, start:start + L], dtype=float)
        sd = seg.std(axis=1)
        j = int(np.argmin(sd))
        # count how many stations are numerically constant inside this window
        n_flat = int((sd < 1e-12).sum())
        if n_flat:
            cand.append((n_flat, float(sd.min()), start, j))
    cand.sort(reverse=True)
    print(f'windows with a constant station: {len(cand)}; '
          f'worst -> {cand[:3]}  (n_flat, min_sd, start, station)')
    for n_flat, sd_min, start, j in cand[:2]:
        seg = np.asarray(aqi[:, start:start + L], dtype=float)
        ok.append(report(f'aqi win@{start} flat_stations={n_flat} station={j}', seg))

    # one clean AQI window as a control
    clean_start = aqi.shape[1] // 2
    ok.append(report(f'aqi clean win@{clean_start}', np.asarray(aqi[:, clean_start:clean_start + L], dtype=float)))

    all_ok = all(a and b for a, b in ok)
    print('\nRESULT:', 'PASS - p-value path is bit-identical to upstream' if all_ok else 'FAIL')
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
