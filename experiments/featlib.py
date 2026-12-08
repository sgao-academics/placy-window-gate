"""Vectorized spectral feature extraction.

Equivalent to the reference ``fft_with_fit`` (per-window log-log OLS on the power
spectrum, lambda = -slope) but roughly two orders of magnitude faster, because all
windows are transformed in one stride-based pass. It additionally returns the
per-window standard errors of the fit, which the detectability analysis needs and
the reference implementation does not expose.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def windowed_spectrum(x, l, stride=1, taper="rect", f_min_rel=1e-5):
    """Return (log_f, log_power, freqs); log_power has shape (n_windows, n_freq)."""
    x = np.asarray(x, dtype=float)
    L = x.shape[0]
    nw = (L - l) // stride + 1
    if nw <= 0:
        raise ValueError(f"window too long: l={l}, L={L}")
    W = sliding_window_view(x, l)[::stride][:nw]

    if taper == "hann":
        w = np.hanning(l)
        # Amplitude compensation: divide by the mean of the taper so the overall
        # level is not attenuated.
        W = W * (w / w.mean())
    elif taper != "rect":
        raise ValueError(taper)

    F = np.fft.rfft(W, axis=1)
    # Match the reference: take the first l//2 bins of fftfreq(l), which drops the
    # Nyquist bin that rfft would otherwise return.
    P = np.abs(F[:, : l // 2]) ** 2
    freqs = np.fft.fftfreq(l, d=1)[: l // 2]
    keep = freqs > f_min_rel
    freqs = freqs[keep]
    P = P[:, keep]
    lf = np.log10(freqs)
    lp = np.log10(np.maximum(P, 1e-300))
    return lf, lp, freqs


def fit_windows(lf, lp, quadratic=False):
    """Per-window OLS.

    Returns lam (=-slope), a (intercept), se_lam, se_a, r2, and, when
    ``quadratic`` is set, gamma, se_gamma and t_gamma.
    """
    X = np.column_stack([np.ones_like(lf), lf] + ([lf ** 2] if quadratic else []))
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = (XtX_inv @ X.T) @ lp.T              # (k, nw)
    resid = lp.T - X @ beta                     # (n_freq, nw)
    n, k = X.shape
    dof = n - k
    sse = (resid ** 2).sum(axis=0)
    sst = ((lp.T - lp.mean(axis=1).reshape(1, -1)) ** 2).sum(axis=0)
    s2 = sse / dof
    se = np.sqrt(np.outer(np.diag(XtX_inv), s2))  # (k, nw)
    out = dict(
        lam=-beta[1],
        a=beta[0],
        se_lam=se[1],
        se_a=se[0],
        r2=np.where(sst > 0, 1 - sse / sst, np.nan),
    )
    if quadratic:
        out["gamma"] = beta[2]
        out["se_gamma"] = se[2]
        out["t_gamma"] = beta[2] / se[2]
    return out


def extract(x, l, stride=1, taper="rect"):
    """Per-window slope, intercept and standard errors for one series."""
    lf, lp, freqs = windowed_spectrum(x, l, stride, taper)
    lin = fit_windows(lf, lp, quadratic=False)
    quad = fit_windows(lf, lp, quadratic=True)
    return dict(
        lam=lin["lam"], a=lin["a"], se_lam=lin["se_lam"], se_a=lin["se_a"],
        r2=lin["r2"],
        t_gamma=quad["t_gamma"], gamma=quad["gamma"],
        n_windows=lam_len(lin),
    )


def lam_len(d):
    return int(d["lam"].shape[0])


def variance_decomposition(lam, se):
    """Injection-free detectability index.

    v_obs = between-window variance; v_noise = mean estimation variance;
    v_sig = v_obs - v_noise; SNR = v_sig / v_noise; D = sqrt(max(SNR, 0)).
    """
    v_obs = float(np.var(lam, ddof=1))
    v_noise = float(np.mean(se ** 2))
    v_sig = max(v_obs - v_noise, 0.0)
    snr = v_sig / v_noise if v_noise > 0 else np.inf
    return dict(v_obs=v_obs, v_noise=v_noise, v_sig=v_sig,
                snr=snr, D=float(np.sqrt(max(snr, 0.0))))
