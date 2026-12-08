# -*- coding: utf-8 -*-
"""p-value forms of the two branches (supplement S7).

Verified element-wise against the upstream implementations by verify_pvals.py.
"""
import numpy as np


def _install(quiet=True):
    import placy_compat
    placy_compat.install(quiet=quiet)


def placy_pvalues(process, max_lags, window_length, stride, quiet=True):
    """Same computation as causal_discovery.placy.PLACy, returning p-values.

    Returns
    -------
    pv : (n, n) float array, pv[i, j] = p-value for "i causes j"; NaN where the pair
         could not be tested.
    n_tested : int
    """
    _install(quiet=quiet)
    from statsmodels.tsa.api import VAR
    from causal_discovery import placy as _P

    # NOTE: call through the module attribute, not `from ... import`, so the one-line
    # compat patch installed above is actually in force (the degenerate-window fix lives
    # on that attribute).
    data_freq = _P.fft_with_fit(process, window_length=window_length, stride=stride)
    n_vars = len(data_freq) // 2
    pv = np.full((n_vars, n_vars), np.nan, dtype=float)

    for caused in range(n_vars):
        for causing in range(n_vars):
            if caused == causing:
                continue
            try:
                selected_data = np.column_stack(
                    (data_freq[caused * 2],
                     data_freq[causing * 2],
                     data_freq[causing * 2 + 1])
                )
                results = VAR(selected_data).fit(maxlags=max_lags)
                test_result = results.test_causality(
                    caused=[0], causing=[1, 2], kind="wald", signif=0.05
                )
                pv[causing, caused] = float(test_result.pvalue)
            except Exception:
                continue

    return pv, int(np.isfinite(pv).sum())


def granger_pvalues(process, max_lags, quiet=True):
    """Same computation as causal_discovery.granger.granger, returning p-values."""
    if quiet:
        import placy_compat
        placy_compat.install(quiet=quiet)
        import causal_discovery.granger as G
        G.print = lambda *a, **k: None
    from statsmodels.tsa.api import VAR
    from causal_discovery.granger import granger  # noqa: F401  (keeps import side effects identical)

    n_vars = len(process)
    pv = np.full((n_vars, n_vars), np.nan, dtype=float)
    for caused in range(n_vars):
        for causing in range(n_vars):
            if caused == causing:
                continue
            try:
                results = VAR(process[[causing, caused]].T).fit(maxlags=max_lags)
                test_result = results.test_causality(
                    caused=1, causing=0, kind="wald", signif=0.05
                )
                pv[causing, caused] = float(test_result.pvalue)
            except Exception:
                continue
    return pv, int(np.isfinite(pv).sum())


def threshold(pv, alpha=0.05, bh=False, acyclic=False):
    """Turn a p-value matrix into the 0/1 matrix the upstream functions would return.

    Order matters and matches upstream: threshold first, then (optionally) prune to a DAG
    using the p-values as the priority order.
    """
    from causal_discovery.placy import benjamini_hochberg_mask

    out = np.zeros(pv.shape, dtype=int)
    mask = np.isfinite(pv)
    if not mask.any():
        return out
    vals = pv[mask]
    if bh:
        rej = benjamini_hochberg_mask(vals, alpha=alpha)
    else:
        rej = vals < alpha
    idx = np.where(mask)
    out[idx[0][rej], idx[1][rej]] = 1

    if acyclic:
        from causal_discovery.placy import make_acyclic
        out = np.asarray(make_acyclic(out.astype(float), np.where(np.isfinite(pv), pv, 1.0)))
    return out.astype(int)
