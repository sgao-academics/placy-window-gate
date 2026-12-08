# -*- coding: utf-8 -*-
"""A one-line surgical fix for the reference spectral fit.

Problem
-------
`analysis/fft_with_fit.py` catches a failed per-window fit and appends a *dict* to the
outer results list, while the normal path appends two lists (lambda, a).  The final
`np.asarray(results)` therefore raises "inhomogeneous shape" as soon as a single window
fails.  On AQI-36 this happens for three windows of one station whose readings are
frozen (a stuck sensor makes the window constant, so every non-DC power bin is zero and
log10 diverges).

Fix
---
The source is read, one string is replaced (the dict append becomes a NaN appended to
both trajectories, which is what the upstream author clearly intended), and the result is
exec'd.  Nothing else is touched, and the vendored file on disk is left byte-identical.

Equivalence
-----------
`verify_compat.py` checks that on a segment with no degenerate window (the river data)
the patched and unpatched functions return identical matrices.
"""
import os
import sys

_PKG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.environ.get('PLACY_UPSTREAM',
                     os.path.join(_PKG, 'third_party', 'placy', 'src'))
FFT_PATH = os.path.join(SRC, 'analysis', 'fft_with_fit.py')

OLD = 'results.append({"lambda": np.nan, "fit_A": np.nan})'
NEW = 'λ.append(np.nan)\n                a.append(np.nan)'

_cache = {}


def _load_patched_source():
    src = open(FFT_PATH, encoding='utf-8').read()
    if OLD not in src:
        raise RuntimeError('upstream except-branch not found; the vendored file changed')
    return src.replace(OLD, NEW, 1)


def fft_with_fit_fixed():
    """Return the patched callable (built once)."""
    if 'fn' in _cache:
        return _cache['fn']
    ns = {'__name__': 'fft_with_fit_compat'}
    exec(compile(_load_patched_source(), FFT_PATH, 'exec'), ns)
    _cache['fn'] = ns['fft_with_fit']
    return _cache['fn']


def install(quiet=True):
    """Make causal_discovery.placy use the patched function.

    With quiet=True the module's per-pair failure printing is silenced: on AQI a station
    with NaN features makes ~70 pairs untestable per window, which would otherwise flood
    the log with one line each.  The failures themselves are still counted downstream.
    """
    sys.path.insert(0, SRC)
    import causal_discovery.placy as P
    P.fft_with_fit = fft_with_fit_fixed()
    if quiet:
        P.print = lambda *a, **k: None
    return P
