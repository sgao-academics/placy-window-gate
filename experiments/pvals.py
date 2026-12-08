"""Continuous p-value matrices for both branches.

The reference ``granger()`` and ``PLACy()`` return a 0/1 adjacency matrix with the
threshold hard-wired, so a calibration curve of nominal alpha against the realized
false-positive rate cannot be read off them. This module re-implements the tests
line by line and returns the p-values instead, keeping the threshold decision
outside.

Replicated from
---------------
granger : causal_discovery/granger.py
          VAR([causing, caused]).fit(maxlags)
          -> test_causality(caused=1, causing=0, kind='wald')
PLACy   : causal_discovery/placy.py
          fft_with_fit -> two trajectories per variable, in the order
          (lambda, a) -> VAR([lambda_caused, lambda_causing, a_causing])
          -> test_causality(caused=[0], causing=[1, 2])

Column order matters and differs between the two. ``granger`` puts the causing
variable at index 0 and the caused at index 1; ``PLACy`` puts the caused
variable's slope at index 0, and both the slope and the intercept of the causing
variable at indices 1 and 2. Any deviation changes the p-value and breaks
comparability with the reference implementation.

Note on the (lambda, a) order: ``fft_with_fit`` appends the slope first and the
intercept second, so ``data_freq[2*i]`` is lambda_i and ``data_freq[2*i + 1]`` is
a_i. The caused variable is therefore read at the even index, which is what makes
the slope the tested quantity and the intercept a covariate.
"""
import numpy as np

import paths  # noqa: F401  (adds the reference implementation to sys.path)

paths.add_import_paths()

from statsmodels.tsa.api import VAR  # noqa: E402
from analysis.fft_with_fit import fft_with_fit  # noqa: E402


def granger_pvals(process, max_lags):
    """pm[i, j]: Wald p-value for 'i causes j'. NaN on the diagonal."""
    process = np.asarray(process, dtype=float)
    n = process.shape[0]
    pm = np.full((n, n), np.nan)
    for caused in range(n):
        for causing in range(n):
            if caused == causing:
                continue
            try:
                res = VAR(process[[causing, caused]].T).fit(maxlags=max_lags)
                t = res.test_causality(caused=1, causing=0, kind="wald")
                pm[causing, caused] = float(t.pvalue)
            except Exception:
                continue
    return pm


def placy_pvals(process, window_length, stride, max_lags):
    """pm[i, j]: PLACy p-value for 'i causes j'. NaN on the diagonal."""
    process = np.asarray(process, dtype=float)
    data_freq = fft_with_fit(process, window_length=window_length, stride=stride)
    n = len(data_freq) // 2
    pm = np.full((n, n), np.nan)
    for caused in range(n):
        for causing in range(n):
            if caused == causing:
                continue
            try:
                # (lambda_caused, lambda_causing, a_causing), see module docstring
                sel = np.column_stack((data_freq[caused * 2],
                                       data_freq[causing * 2],
                                       data_freq[causing * 2 + 1]))
                res = VAR(sel).fit(maxlags=max_lags)
                t = res.test_causality(caused=[0], causing=[1, 2], kind="wald")
                pm[causing, caused] = float(t.pvalue)
            except Exception:
                continue
    return pm


def to_adj(pm, signif=0.05):
    """p-value matrix -> 0/1 adjacency.

    Matches the reference semantics, where a NaN comparison counts as False.
    """
    adj = np.zeros(pm.shape, dtype=int)
    m = (~np.isnan(pm)) & (pm < signif)
    adj[m] = 1
    return adj
