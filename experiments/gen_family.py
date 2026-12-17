"""A second generator family: linear Gaussian processes with the same truth graph
distribution, the same innovations and the same lag-5 injection as the reference.

The reference generator (``oup_det``) is a discretised Ornstein--Uhlenbeck process
with a non-linear drift, post-hoc additive injection.  The two generators here keep
the graph draw, the innovation (Gaussian white plus a power-law component drawn with
``colorednoise``), the lag and the injection strength grid, and change only the
dynamics:

``var2_process``
    a coupled AR(2)/VAR(2) recursion, x_j(t) = phi1 x_j(t-1) + phi2 x_j(t-2)
    + sqrt(dt) eta_j(t), with one slow root rho = 0.998 (the decay the reference
    OU has at dt/tau_c = 0.01/5) and one fast root 0.2.  The coupling is the same
    post-hoc additive term as the reference, x_j(t) += C g(x_i(t-lag)).

``fft_process``
    a spectrum-first generator: each variable is an independent Gaussian series
    drawn in the frequency domain with amplitudes |f|^{-beta/2} (power-law) plus
    white noise, with no recursion at all.  The same additive injection is applied
    afterwards.

Both return the same dict as ``oup_det`` / ``oup_alt``: causal_matrix,
strength_matrix, lag_matrix, process.
"""
import numpy as np
import colorednoise as cn

from oup_alt import topology_matrix, _g


def _innovations(n_vars, length, σ_g, σ_b, noise_exponent, rng_seed):
    """White Gaussian plus the power-law component, drawn as in the reference."""
    η = np.random.normal(loc=0, scale=σ_g, size=(n_vars, length))
    if σ_b:
        η += np.asarray([cn.powerlaw_psd_gaussian(noise_exponent, length,
                                                  random_state=rng_seed + 7 + i)
                         for i in range(n_vars)]) * σ_b
    return η


def _inject(ou, causal_matrix, strength_matrix, lag_matrix, lag, length,
            causal_exponent=1, g_shape="power"):
    n_vars = ou.shape[0]
    for i, j in zip(*np.where(causal_matrix == 1)):
        lag_idx = lag_matrix[i, j]
        if 0 < lag_idx < length:
            g = _g(ou[i, :-lag_idx], g_shape, causal_exponent)
            ou[j, lag_idx:] += strength_matrix[i, j] * g
    ou = ou[:, n_vars * lag:]
    return ou


def var2_process(n_vars, length, prob_edge, lag, causal_strength,
                 σ_g=1.0, σ_b=0.0, noise_exponent=2, rho=0.998, rho_fast=0.2,
                 dt=0.01, rng_seed=0, topology="dag", causal_exponent=1,
                 g_shape="power"):
    """Coupled linear Gaussian AR(2)/VAR(2) with the reference injection."""
    causal_matrix = topology_matrix(n_vars, prob_edge, topology)
    strength_matrix = causal_strength * causal_matrix
    lag_matrix = lag * causal_matrix

    η = _innovations(n_vars, length, σ_g, σ_b, noise_exponent, rng_seed)
    phi1, phi2 = rho + rho_fast, -rho * rho_fast
    ou = np.zeros((n_vars, length))
    ou[:, 0] = 1.0
    ou[:, 1] = 1.0
    for l in range(2, length):
        ou[:, l] = phi1 * ou[:, l - 1] + phi2 * ou[:, l - 2] + np.sqrt(dt) * η[:, l]

    ou = _inject(ou, causal_matrix, strength_matrix, lag_matrix, lag, length,
                 causal_exponent, g_shape)
    ou = (ou.T / ou[:, 0]).T
    return dict(causal_matrix=causal_matrix, strength_matrix=strength_matrix,
                lag_matrix=lag_matrix, process=ou)


def fft_process(n_vars, length, prob_edge, lag, causal_strength,
                σ_g=1.0, σ_b=0.0, noise_exponent=2.0, rng_seed=0,
                topology="dag", causal_exponent=1, g_shape="power"):
    """Spectrum-first Gaussian series: white plus power-law, no recursion.

    Each variable's power-law component is built from a random-phase spectrum with
    amplitudes f^{-beta/2}, normalised to sample sd sigma_b; the white part is
    i.i.d. Gaussian with sd sigma_g.  The same post-hoc additive injection follows.
    """
    causal_matrix = topology_matrix(n_vars, prob_edge, topology)
    strength_matrix = causal_strength * causal_matrix
    lag_matrix = lag * causal_matrix

    f = np.fft.rfftfreq(length)
    ou = np.zeros((n_vars, length))
    for i in range(n_vars):
        x = np.random.normal(loc=0, scale=σ_g, size=length)
        if σ_b:
            ph = np.random.uniform(0, 2 * np.pi, size=f.size)
            amp = np.zeros_like(f)
            amp[1:] = f[1:] ** (-float(noise_exponent) / 2.0)
            z = amp * np.exp(1j * ph)
            z[0] = 0.0
            if length % 2 == 0:
                z[-1] = 0.0
            c = np.fft.irfft(z, n=length)
            x = x + c * (σ_b / (c.std() + 1e-12))
        ou[i] = x

    ou = _inject(ou, causal_matrix, strength_matrix, lag_matrix, lag, length,
                 causal_exponent, g_shape)
    return dict(causal_matrix=causal_matrix, strength_matrix=strength_matrix,
                lag_matrix=lag_matrix, process=ou)
