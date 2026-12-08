"""A null-corrected measure of how much a candidate factor explains a target.

Why a null correction is needed
-------------------------------
With post-hoc injection the coupling is added to an already generated trajectory,
while the colored component carries a 1/f-brownian share. Both make every series
close to a unit root, and regressing two independent near-unit-root series on each
other yields a high R^2 (the Yule spurious-regression effect). Measured on our
grid, the baseline partial R^2 is about 0.11 at sigma_b = 0 and about 0.33 at
sigma_b = 1, independent of coupling strength: the inflation is a property of the
noise, not of the graph.

Correction: for each ordered pair, circularly shift the candidate factor (this
preserves its power spectrum point by point and destroys only the temporal
alignment) and use the shifted partial R^2 as that pair's null. The gate value is

    g = median_ij( pr2_real(i,j) - mean_shift pr2_null(i,j) )

Noise color raises the real and the null together, so the difference cancels most
of it.

Partial R^2 for an ordered pair i -> j
--------------------------------------
    RSS_r = || y_j - [1, y_j lags] b ||^2            (restricted: target lags only)
    RSS_f = || y_j - [1, y_j lags, x_i lags] b ||^2  (full: plus candidate lags)
    partial R2 = max(0, 1 - RSS_f / RSS_r)
"""
import numpy as np


def _lagged(arr, k):
    """(T, d) -> X of shape (T-k, d*k), Y of shape (T-k, d).

    Columns are ordered by lag first, then by variable, matching the layout the
    index arithmetic below assumes.
    """
    T, d = arr.shape
    n = T - k
    X = np.empty((n, d * k), dtype=np.float64)
    for lag in range(1, k + 1):
        X[:, (lag - 1) * d: lag * d] = arr[k - lag: T - lag]
    Y = arr[k:]
    return X, Y


def _rss(X, y):
    """Residual sum of squares of a least-squares fit with an intercept."""
    A = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ coef
    return float(r @ r)


def _pr2_matrix(arr, max_lags):
    """pr2[i, j]: partial R^2 of j explained by the lags of i. Zero on the diagonal."""
    T, d = arr.shape
    X, Y = _lagged(arr, max_lags)
    rss_r = np.empty(d)
    for j in range(d):
        cols = [j * max_lags + a for a in range(max_lags)]
        rss_r[j] = _rss(X[:, cols], Y[:, j])

    pr2 = np.zeros((d, d))
    for j in range(d):
        cj = [j * max_lags + a for a in range(max_lags)]
        for i in range(d):
            if i == j:
                continue
            ci = [i * max_lags + a for a in range(max_lags)]
            rss_f = _rss(X[:, cj + ci], Y[:, j])
            pr2[i, j] = max(0.0, 1.0 - rss_f / rss_r[j])
    return pr2


def _offdiag(a):
    d = a.shape[0]
    return a[~np.eye(d, dtype=bool)]


def gate_stats(proc, max_lags=10, null_shifts=None):
    """Null-corrected gate value for one realization.

    Parameters
    ----------
    proc : (d, T) ndarray
    max_lags : int
    null_shifts : list of shift lengths; defaults to T//5, 2T//5, 3T//5, 4T//5

    Returns
    -------
    dict with g (corrected median), g_mean, raw_median, null_median, pr2, pr2_corr
    """
    arr = np.asarray(proc, dtype=np.float64).T          # (T, d)
    T, d = arr.shape
    if null_shifts is None:
        null_shifts = [max(1, int(T * f)) for f in (0.2, 0.4, 0.6, 0.8)]

    pr2_real = _pr2_matrix(arr, max_lags)
    real = _offdiag(pr2_real)

    nulls = []
    for s in null_shifts:
        shifted = arr.copy()
        for i in range(d):
            shifted[:, i] = np.roll(arr[:, i], s)
        nulls.append(_offdiag(_pr2_matrix(shifted, max_lags)))
    null = np.mean(nulls, axis=0)

    corr = real - null
    return dict(g=float(np.median(corr)),
                g_mean=float(corr.mean()),
                raw_median=float(np.median(real)),
                null_median=float(np.median(null)),
                pr2=pr2_real,
                pr2_corr=corr)
