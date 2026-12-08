# -*- coding: utf-8 -*-
"""Score every configuration that run_aqi2.py has written, on a common footing.

Configurations are discovered from the checkpoint tree, so adding a protocol knob later
means running the experiment, not editing this file.  For each one:

  * F1 / TNR / detection rate for both branches, per reference-graph density
  * the paired spectral-minus-time F1 difference and an exact sign test
  * the density at which the sign of that difference flips

Also reports the effect of the two decision-level knobs (BH-FDR, acyclicity) on the
baseline configuration, and the truth density implied by the published (F1, TNR).
"""
import json
import os
import re
import sys

import numpy as np
from scipy.stats import binomtest
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.environ.get('PLACY_UPSTREAM', os.path.join(ROOT, 'third_party', 'placy', 'src')))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'aqi'))

import aqi_pvals as pvals  # noqa: E402

DATA = os.environ.get('AQI_DATA', os.path.join(ROOT, 'data', 'aqi', 'built'))
CKPT_ROOT = os.environ.get('AQI_RESULTS', os.path.join(ROOT, 'results', 'aqi'))
KS = tuple(range(1, 13))
ALPHA = 0.05


def knn_graph(dist, k):
    n = dist.shape[0]
    A = np.zeros((n, n), dtype=float)
    for i in range(n):
        order = np.argsort(dist[i])
        A[i, [j for j in order if j != i][:k]] = 1.0
    A = ((A + A.T) > 0).astype(float)
    np.fill_diagonal(A, 0.0)
    return A


def metrics(pred, true):
    n = true.shape[0]
    off = ~np.eye(n, dtype=bool)
    p, t = pred[off].astype(int), true[off].astype(int)
    tp = int(((p == 1) & (t == 1)).sum())
    fp = int(((p == 1) & (t == 0)).sum())
    fn = int(((p == 0) & (t == 1)).sum())
    tn = int(((p == 0) & (t == 0)).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return dict(f1=f1,
                tnr=(tn / (tn + fp)) if (tn + fp) else float('nan'),
                tpr=(tp / (tp + fn)) if (tp + fn) else float('nan'),
                det=(tp + fp) / (n * (n - 1)))


def discover():
    out = []
    if not os.path.isdir(CKPT_ROOT):
        return out
    for name in sorted(os.listdir(CKPT_ROOT)):
        d = os.path.join(CKPT_ROOT, name)
        if not os.path.isdir(os.path.join(d, 'mats')):
            continue
        wins = sorted(f for f in os.listdir(os.path.join(d, 'mats')) if f.endswith('_placy.npy'))
        if not wins:
            continue
        sup = os.path.join(d, 'summary.json')
        proto = json.load(open(sup, encoding='utf-8'))['protocol'] if os.path.exists(sup) else {}
        out.append((name, d, len(wins), proto))
    return out


def load(d, n_win):
    mats = {'granger': [], 'placy': []}
    for br in mats:
        for i in range(n_win):
            mats[br].append(np.load(os.path.join(d, 'mats', f'win{i:02d}_{br}.npy')))
    return mats


def evaluate(mats, truth, alpha=ALPHA, bh=False, acyclic=False):
    r = {}
    for br in ('granger', 'placy'):
        r[br] = [metrics(pvals.threshold(pv, alpha, bh, acyclic), truth) for pv in mats[br]]
    agg = {br: {k: float(np.nanmean([m[k] for m in r[br]])) for k in ('f1', 'tnr', 'tpr', 'det')}
           for br in r}
    d = [a['f1'] - b['f1'] for a, b in zip(r['placy'], r['granger'])]
    npos = sum(1 for x in d if x > 1e-12)
    nt = sum(1 for x in d if abs(x) > 1e-12)
    agg['diff'] = float(np.mean(d))
    agg['npos'] = npos
    agg['nt'] = nt
    agg['p'] = float(binomtest(npos, nt, 0.5).pvalue) if nt else 1.0
    return agg


def main():
    dist = np.load(os.path.join(DATA, 'aqi_dist.npy'))
    n = dist.shape[0]
    graphs = {k: knn_graph(dist, k) for k in KS}
    dens = {k: graphs[k].sum() / (n * (n - 1)) for k in KS}
    configs = discover()

    print('=== configurations found ===')
    for name, d, nw, proto in configs:
        print(f'  {name:22s} windows={nw:3d}  L={proto.get("L","?")}  '
              f'max_lags={proto.get("max_lags","?")}  w={proto.get("window_length","?")}')

    allres = {}
    for name, d, nw, proto in configs:
        mats = load(d, nw)
        allres[name] = {k: evaluate(mats, graphs[k]) for k in KS}

    # ---- the headline table: does the winner flip, and where? -------------
    print(f'\n=== F1(spectral) - F1(time), alpha={ALPHA}, no correction ===')
    print('config           ' + ''.join(f'k={k:<5d}' for k in KS))
    for name in allres:
        row = f'{name:16s} '
        for k in KS:
            row += f'{allres[name][k]["diff"]:+.3f} '
        print(row)

    print('\n=== sign test: windows where spectral beats time ===')
    print('config           ' + ''.join(f'k={k:<6d}' for k in KS))
    for name in allres:
        row = f'{name:16s} '
        for k in KS:
            a = allres[name][k]
            row += f'{a["npos"]:2d}/{a["nt"]:<2d}  '
        print(row)

    # The direction of the comparison is fixed in advance, so the supplement quotes the
    # one-sided p.  Both are printed here so that a reader can diff either against the
    # manuscript without guessing which convention was used.
    print('\n=== k=1 sign test, both conventions ===')
    print(f'{"config":18s} {"wins":>8s} {"p one-sided":>13s} {"p two-sided":>13s}')
    for name in allres:
        a = allres[name][1]
        one = binomtest(a['npos'], a['nt'], 0.5, alternative='greater').pvalue
        two = binomtest(a['npos'], a['nt'], 0.5).pvalue
        print(f'{name:18s} {a["npos"]:3d}/{a["nt"]:<4d} {one:13.4e} {two:13.4e}')
    nsig = sum(1 for n in allres
               if binomtest(allres[n][1]['npos'], allres[n][1]['nt'], 0.5,
                            alternative='greater').pvalue < 0.05)
    npos = sum(1 for n in allres if allres[n][1]['diff'] > 0)
    print(f'\n {npos} of {len(allres)} configurations lead at k=1; '
          f'{nsig} of {len(allres)} significant at 0.05 (one-sided)')

    print('\n=== flip point (first k where the mean difference turns negative) ===')
    for name in allres:
        flip = None
        for k in KS:
            if allres[name][k]['diff'] < 0:
                flip = k
                break
        d_flip = f'density {dens[flip]:.3f}' if flip else 'none up to k=12'
        print(f'  {name:16s} k={flip if flip else ">12":>3}  {d_flip}')

    # ---- absolute levels --------------------------------------------------
    print('\n=== absolute values, alpha=0.05, no correction ===')
    for name in allres:
        nw = [c[2] for c in configs if c[0] == name][0]
        for k in (1, 3, 5, 7, 10):
            a = allres[name][k]
            print(f'  {name:16s} k={k:2d} d={dens[k]:.3f} ({nw:2d} win)  '
                  f'F1 g={a["granger"]["f1"]:.3f} p={a["placy"]["f1"]:.3f}  '
                  f'TNR g={a["granger"]["tnr"]:.3f} p={a["placy"]["tnr"]:.3f}  '
                  f'det g={a["granger"]["det"]:.3f} p={a["placy"]["det"]:.3f}')
        print()

    # ---- decision-level knobs on the baseline ----------------------------
    base = [c for c in configs if c[0] == 'std']
    if base:
        name, d, nw, _ = base[0]
        mats = load(d, nw)
        print(f'=== decision knobs on {name} (F1 spectral / time) ===')
        for tag, kw in (('alpha=.05', dict(alpha=0.05)),
                        ('alpha=.01', dict(alpha=0.01)),
                        ('alpha=.05 BH', dict(alpha=0.05, bh=True)),
                        ('alpha=.05 DAG', dict(alpha=0.05, acyclic=True))):
            cells = []
            for k in (1, 3, 5, 7):
                a = evaluate(mats, graphs[k], **kw)
                cells.append(f'k{k}: {a["placy"]["f1"]:.3f}/{a["granger"]["f1"]:.3f} '
                             f'({a["npos"]}/{a["nt"]})')
            print(f'  {tag:14s} ' + '  '.join(cells))

    # ---- density implied by the published numbers ------------------------
    TOT = n * (n - 1)
    print('\n=== truth density implied by published numbers ===')
    for f1, tnr, tag in ((0.41, 0.22, 'AQI, the method'), (0.45, 0.66, 'AQI, comparison')):
        for r in (1.0, 0.5):
            def resid(E, f1=f1, tnr=tnr, r=r):
                m = TOT - tnr * (TOT - E)
                return 2 * r * E / (r * E + m) - f1 if m > 0 else 1e9
            try:
                E = brentq(resid, 1.0, TOT * 0.999)
                print(f'  {tag:16s} F1={f1} TNR={tnr} recall={r:.1f} -> '
                      f'{E:6.1f} edges, density {E/TOT:.3f}')
            except Exception:
                print(f'  {tag:16s} F1={f1} TNR={tnr} recall={r:.1f} -> no solution')

    json.dump({name: {str(k): allres[name][k] for k in KS} for name in allres},
              open(os.path.join(CKPT_ROOT, 'sweep_all.json'), 'w',
                   encoding='utf-8'), indent=2, ensure_ascii=False)
    print('\nwritten ->', os.path.join(CKPT_ROOT, 'sweep_all.json'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
