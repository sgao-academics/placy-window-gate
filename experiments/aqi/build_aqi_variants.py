# -*- coding: utf-8 -*-
"""Build the preprocessing variants of the AQI-36 arrays.

Rationale
---------
The published pipeline standardises each station.  For the two branches used here the
VAR Wald statistic is invariant to a per-column positive rescaling, so "raw values"
and "z-scored values" are literally the same test - that arm would only burn CPU.
What *can* move the result is a change of shape:

  std      z-score, the current baseline (already built by build_aqi.py)
  log      log1p then z-score; PM2.5 is right-skewed with a heavy upper tail
  diff     first difference then z-score; removes the slow seasonal drift
  deseason subtract a centred 24 h rolling median, then z-score; removes the diurnal cycle

Every variant keeps (stations, time) and the same station order, so the distance-based
reference graphs built by build_aqi.py apply unchanged.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.environ.get('AQI_RAW', os.path.join(HERE, '_raw'))
OUT = os.environ.get('AQI_DATA', os.path.join(HERE, 'built'))


def load_raw():
    import zipfile
    zp = os.path.join(RAW, 'STMVL-Release.zip')
    with zipfile.ZipFile(zp) as z:
        ground = z.read('Code/STMVL/SampleData/pm25_ground.txt').decode('utf-8', 'replace')
    lines = ground.splitlines()
    ids = lines[0].split(',')[1:]
    vals = np.full((len(lines) - 1, len(ids)), np.nan)
    for i, ln in enumerate(lines[1:]):
        parts = ln.split(',')
        for j, tok in enumerate(parts[1:]):
            if tok.strip():
                vals[i, j] = float(tok)
    return ids, vals


def interpolate(vals):
    out = vals.copy()
    n, m = out.shape
    x = np.arange(n)
    for j in range(m):
        col = out[:, j]
        good = ~np.isnan(col)
        if good.sum() < 2:
            continue
        col[~good] = np.interp(x[~good], x[good], col[good])
        out[:, j] = col
    return out


def zscore(a):
    sd = a.std(axis=0, ddof=1)
    return (a - a.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def rolling_median_24(a):
    """Centred 24 h rolling median, column-wise, edges held."""
    n = a.shape[0]
    half = 12
    out = np.empty_like(a)
    pad = np.pad(a, ((half, half), (0, 0)), mode='edge')
    for i in range(n):
        out[i] = np.median(pad[i:i + 2 * half + 1], axis=0)
    return out


def main():
    ids, raw = load_raw()
    base = interpolate(raw)
    variants = {}

    variants['std'] = zscore(base)
    variants['log'] = zscore(np.log1p(np.clip(base, 0, None)))
    variants['diff'] = zscore(np.diff(base, axis=0))
    variants['deseason'] = zscore(base - rolling_median_24(base))

    for name, arr in variants.items():
        a = np.ascontiguousarray(arr.T)          # (stations, time)
        assert a.shape[0] == len(ids), (name, a.shape)
        assert np.isfinite(a).all(), name
        p = os.path.join(OUT, f'aqi_{name}.npy')
        np.save(p, a)
        # the two branches are scale-invariant, but check the claim on real data
        print(f'{name:9s} {a.shape}  mean|.| {np.abs(a).mean():.3f}  -> {os.path.basename(p)}')

    # raw (no standardisation) is written once so the invariance claim can be tested
    np.save(os.path.join(OUT, 'aqi_raw.npy'), np.ascontiguousarray(base.T))
    print('raw', base.T.shape, '(no standardisation; kept only to test scale invariance)')


if __name__ == '__main__':
    main()
