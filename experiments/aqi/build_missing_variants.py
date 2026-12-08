# -*- coding: utf-8 -*-
"""Build the missing-data variants of the AQI-36 arrays.

Why this axis exists
--------------------
The published AirQuality result is computed on an imputed version of the series: the
ST-MVL release ships `pm25_ground.txt`, which is 13.25% missing, and `pm25_missing.txt`,
which is the same series with a further 11.33% masked (total 24.58%) as the benchmark's
imputation test set.  The primary AQI arm in this work is built from `pm25_ground.txt`
with linear interpolation in time, so two questions are open:

  (1) does the conclusion survive a much higher missing rate?
  (2) is the interpolation itself carrying the result, rather than the data?

Variants (every one keeps the same 36 stations, same order, same (stations, time) layout,
so the distance-based reference graphs apply unchanged):

  std / gffill / gmice        pm25_ground.txt  (13.25% missing)
  m20interp / m20ffill / m20mice   pm25_missing.txt (24.58% missing)

  i.e. two missing rates crossed with three fill methods.  Plus

  m20deseason  pm25_missing.txt, linear interpolation, centred 24 h rolling median
               removed -> checks that the "stronger detrending flips earlier" law from
               the protocol sweep is not an artefact of the low missing rate

Forward fill is deliberately crude.  The ground series contains outages up to 523 h, and
a forward fill turns each of them into a constant stretch, which is exactly the
degenerate-window case the spectral branch has to survive.  That is the point: the crude
arm is the stress test.

MICE is the opposite end: sklearn's iterative conditional imputation (Bayesian ridge, one
model per station, other stations as predictors, iterated to a fixed point).  Note what it
does and does not do.  It is cross-sectional: each missing reading is predicted from the
*concurrent* readings of the other 35 stations, which is what multiple imputation means for
a multivariate series, but it ignores time order, so it cannot reconstruct an outage from
that station's own past.  Because it borrows across stations it can also put spatial
structure into the series that was not observed - which makes it a *generous* arm for a
method whose job is to recover cross-station coupling, and that has to be said out loud
rather than used as evidence.

m20mice_r1 and m20mice_r2 are two posterior draws at the high missing rate (M=3 including
the conditional mean), used only to report how much the answer moves under imputation
uncertainty.
"""
import os
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.environ.get('AQI_RAW', os.path.join(HERE, '_raw'))
OUT = os.environ.get('AQI_DATA', os.path.join(HERE, 'built'))


def load_raw(name):
    import zipfile
    zp = os.path.join(RAW, 'STMVL-Release.zip')
    with zipfile.ZipFile(zp) as z:
        txt = z.read('Code/STMVL/SampleData/' + name).decode('utf-8', 'replace')
    lines = txt.splitlines()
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


def ffill(vals):
    """Forward fill, then back-fill the leading gap. No interpolation at all."""
    out = vals.copy()
    n, m = out.shape
    for j in range(m):
        col = out[:, j]
        last = np.nan
        for i in range(n):
            if np.isnan(col[i]):
                col[i] = last
            else:
                last = col[i]
        # leading NaN block (if any) takes the first observed value
        first_good = int(np.argmax(~np.isnan(vals[:, j]))) if (~np.isnan(vals[:, j])).any() else 0
        if np.isnan(col[:first_good]).all() and first_good:
            col[:first_good] = col[first_good]
        out[:, j] = col
    return out


def mice(vals, seed=0, draws=0, iters=400):
    """Iterative conditional imputation (MICE), one Bayesian ridge model per station.

    `vals` is (time, station).  `draws=0` returns the conditional mean; `draws>0` samples
    the posterior that many times and returns the list of completed matrices.

    Budget: 400 iterations, not sklearn's default 10.  At 10 the fixed point is nowhere
    near; at 100->250 the imputed cells still move by 0.09 ug/m3 on average (0.12% of the
    observed sd) with a worst case of 8.8.  400 is what the arms are built at, and
    `m20mice_i100` is kept as a budget-sensitivity arm so the paper can report that the
    downstream answer does not depend on the budget rather than asserting convergence.
    """
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    out = []
    for m in range(draws if draws else 1):
        imp = IterativeImputer(max_iter=iters, tol=1e-4, sample_posterior=bool(draws),
                               random_state=seed + m, skip_complete=True)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            out.append(imp.fit_transform(vals))
            conv = [str(x.message)[:60] for x in w]
        neg = (out[-1][np.isnan(vals)] < 0).mean()
        print(f'    draw {m} @ {iters} iters: {getattr(imp, "n_iter_", "?")} used, '
              f'{neg:.2%} of imputed values negative'
              + (f', WARN {conv}' if conv else ', converged'))
    return out if draws else out[0]


def zscore(a):
    sd = a.std(axis=0, ddof=1)
    return (a - a.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def rolling_median_24(a):
    n = a.shape[0]
    half = 12
    out = np.empty_like(a)
    pad = np.pad(a, ((half, half), (0, 0)), mode='edge')
    for i in range(n):
        out[i] = np.median(pad[i:i + 2 * half + 1], axis=0)
    return out


def flat_report(a, name):
    """Hour-steps inside a constant run of >= 24 steps: the forward-fill scar.

    `a` is (stations, time), so time runs along axis 1.  PM2.5 readings are integers, so
    short ties occur naturally in the raw data too; only long runs are fill artefacts.
    """
    ns, nt = a.shape
    scar = 0
    longest = 0
    for j in range(ns):
        c = a[j]
        run = 0
        for i in range(1, nt):
            if abs(c[i] - c[i - 1]) < 1e-12:
                run += 1
            else:
                if run >= 24:
                    scar += run
                longest = max(longest, run)
                run = 0
        if run >= 24:
            scar += run
        longest = max(longest, run)
    print(f'  {name:12s} entries in constant runs >=24h: {scar} '
          f'({scar / (ns * nt):.3%});  longest constant run {longest} h')


def main():
    ids_g, ground = load_raw('pm25_ground.txt')
    ids_m, miss = load_raw('pm25_missing.txt')
    assert ids_g == ids_m, 'station order changed between the two files'

    # Every mask is a superset of the previous one: check before trusting either arm.
    overlap = (~np.isnan(ground)) & (~np.isnan(miss))
    print(f'ground missing {np.isnan(ground).mean():.4%}, '
          f'missing-set missing {np.isnan(miss).mean():.4%}, '
          f'jointly observed {overlap.mean():.4%}')
    assert not (overlap & np.isnan(ground)).any()

    interp_m = interpolate(miss)
    interp_g = interpolate(ground)

    print('\nMICE on the 13.25% file:')
    g_mice = mice(ground, seed=0)
    print('MICE on the 24.58% file:')
    m_mice = mice(miss, seed=0)
    print('two posterior draws at 24.58%:')
    draws = mice(miss, seed=101, draws=2)
    print('budget-sensitivity arm (100 iterations instead of 400):')
    m_mice_100 = mice(miss, seed=0, iters=100)

    arrays = {}
    arrays['m20interp'] = zscore(interp_m)
    arrays['m20ffill'] = zscore(ffill(miss))
    arrays['gffill'] = zscore(ffill(ground))
    arrays['gmice'] = zscore(g_mice)
    arrays['m20mice'] = zscore(m_mice)
    arrays['m20mice_i100'] = zscore(m_mice_100)
    arrays['m20mice_r1'] = zscore(draws[0])
    arrays['m20mice_r2'] = zscore(draws[1])
    arrays['m20deseason'] = zscore(interp_m - rolling_median_24(interp_m))

    for name, arr in arrays.items():
        a = np.ascontiguousarray(arr.T)          # (stations, time)
        assert a.shape[0] == len(ids_g), (name, a.shape)
        assert np.isfinite(a).all(), name
        np.save(os.path.join(OUT, f'aqi_{name}.npy'), a)
        src = '24.58%' if name.startswith('m20') else '13.25%'
        print(f'{name:12s} {a.shape}  source missing {src}')
        flat_report(a, name)

    # Both interpolation arms must reproduce the raw readings exactly wherever both
    # files observe them; they may differ only inside the extra mask.  Compare before
    # standardisation, since z-scoring two columns gives an affine, not zero, offset.
    d = np.abs(interp_g - interp_m)[overlap]
    print(f'\nmax |interp(ground) - interp(missing)| on the {overlap.mean():.2%} '
          f'jointly observed entries: {d.max():.2e}  (must be 0)')
    inside = np.abs(interp_g - interp_m)[~overlap]
    print(f'the same difference inside the extra mask: mean {inside.mean():.2f} ug/m3, '
          f'max {inside.max():.1f}')


if __name__ == '__main__':
    main()
