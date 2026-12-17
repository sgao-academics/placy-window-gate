"""Generator variants that probe the assumptions outside the released one.

``oup_det`` is the released generator with the colored component seeded, and it is
what every number in the paper comes from.  This module reuses its arithmetic line
for line and adds switches that the released generator does not have:

  * ``injection="multiplicative"`` replaces the additive post-hoc injection

        x_j(t) <- x_j(t) + C * g(x_i(t - tau))

    by the multiplicative form

        x_j(t) <- x_j(t) * (1 + C * g(x_i(t - tau))),

    with the same signed power g(x) = sgn(x) |x|^gamma, lag and causal matrix.
    ``injection="multiplicative_unit"`` divides the source factor by its own
    standard deviation over the injected span, so that C is unit-free:

        x_j(t) <- x_j(t) * (1 + C * g(x_i(t - tau)) / sd(g(x_i))).

  * ``noise_exponents`` (a length-``n_vars`` list) lets each variable carry its own
    colored-noise exponent instead of sharing ``noise_exponent``.

  * ``lag`` is passed through unchanged, so longer lags need no new code.

  * ``g_shape`` selects a non-linear source function applied inside the injection:
    ``"power"`` (default, the released sgn(x)|x|^gamma), ``"tanh"``, ``"sign"``
    (threshold at zero, the saturated limit of a power), or ``"square"``.

  * ``break_mode`` injects only on part of the record: ``"on"`` keeps the injection
    for t >= break_frac * length (coupling switched on at the break), ``"off"``
    keeps it for t < break_frac * length (coupling switched off).  The coupling
    strength is the same C on the injected part; the rest of the record is a
    no-coupling copy of the same generator (a structural break in the mean of the
    causal effect, not in the marginals).

  * ``drift`` adds a deterministic linear trend of slope ``drift * sd(x_j)`` over
    the record to every variable after normalisation:  x_j(t) <- x_j(t) +
    drift * sd_j * t / T.

  * ``rw`` adds an independent unit-root component to every variable: a Gaussian
    random walk standardised to unit sample standard deviation, scaled to
    ``rw * sd(x_j)``.

  * ``topology`` selects the truth graph: ``"dag"`` (default, the released random
    upper-triangular draw with edge probability ``prob_edge``), ``"chain"``
    (i -> i+1) or ``"ring"`` (i -> i+1 mod n, a directed cycle).  For N=5 the ring
    and the released design both have 5 edges out of 20 ordered pairs.

With ``injection="additive"``, ``g_shape="power"``, ``break_mode=None``,
``drift=0.0``, ``rw=0.0`` and ``topology="dag"`` the output is bit-identical
to ``oup_det.ou_process_det`` (checked in ``run_gen.py`` and ``run_r3.py``).
"""
import numpy as np
import colorednoise as cn


def _g(x, shape, exponent):
    if shape == "power":
        return np.sign(x) * np.power(np.abs(x), exponent)
    if shape == "tanh":
        return np.tanh(x)
    if shape == "sign":
        return np.sign(x)
    if shape == "square":
        return np.square(x)
    raise ValueError(f"unknown g_shape {shape!r}")


def topology_matrix(n_vars, prob_edge, topology="dag"):
    """Truth graph: the released random DAG, a chain, or a directed ring."""
    if topology == "dag":
        return np.triu((np.random.rand(n_vars, n_vars) < prob_edge).astype(int), k=1)
    m = np.zeros((n_vars, n_vars), dtype=int)
    if topology == "chain":
        for i in range(n_vars - 1):
            m[i, i + 1] = 1
        return m
    if topology == "ring":
        for i in range(n_vars):
            m[i, (i + 1) % n_vars] = 1
        return m
    raise ValueError(f"unknown topology {topology!r}")


def ou_process_alt(n_vars, length, prob_edge, lag, causal_strength,
                   post_causality=True, σ_g=0.5, σ_b=0.0, tau_c=1 / 0.7,
                   noise_exponent=2, decay_exponent=1, causal_exponent=1,
                   dt=0.01, stationary=True, rng_seed=0,
                   injection="additive", noise_exponents=None,
                   g_shape="power", break_mode=None, break_frac=0.5,
                   drift=0.0, rw=0.0, topology="dag"):
    """The released generator plus multiplicative injection / exponent switches."""
    causal_matrix = topology_matrix(n_vars, prob_edge, topology)
    strength_matrix = causal_strength * causal_matrix
    lag_matrix = lag * causal_matrix

    ou = np.ones((n_vars, length))
    if not stationary:
        ou *= 100

    if noise_exponents is None:
        noise_exponents = [noise_exponent] * n_vars
    η = np.random.normal(loc=0, scale=σ_g, size=(n_vars, length))
    η += np.asarray([cn.powerlaw_psd_gaussian(noise_exponents[i], length,
                                              random_state=rng_seed + 7 + i)
                     for i in range(n_vars)]) * σ_b

    for l in range(1, length):
        decay_term = (-np.sign(ou[:, l - 1])
                      * np.power(np.abs(ou[:, l - 1]), decay_exponent) / tau_c)
        if not post_causality and l > lag:
            decay_term += causal_strength * np.dot(
                causal_matrix.T,
                np.sign(ou[:, l - lag]) * np.power(np.abs(ou[:, l - lag]), causal_exponent))
        ou[:, l] = ou[:, l - 1] + dt * decay_term + np.sqrt(dt) * η[:, l]

    if break_mode not in (None, "on", "off"):
        raise ValueError(f"unknown break_mode {break_mode!r}")

    if post_causality:
        for i, j in zip(*np.where(causal_matrix == 1)):
            lag_idx = lag_matrix[i, j]
            if 0 < lag_idx < length:
                g = _g(ou[i, :-lag_idx], g_shape, causal_exponent)
                if break_mode is not None:
                    t = np.arange(lag_idx, length)
                    keep = (t >= int(length * break_frac)) if break_mode == "on" \
                        else (t < int(length * break_frac))
                    g = g * keep
                if injection == "multiplicative":
                    ou[j, lag_idx:] *= (1.0 + strength_matrix[i, j] * g)
                elif injection == "multiplicative_unit":
                    ou[j, lag_idx:] *= (1.0 + strength_matrix[i, j]
                                        * g / max(float(np.std(g)), 1e-9))
                elif injection == "additive":
                    ou[j, lag_idx:] += strength_matrix[i, j] * g
                else:
                    raise ValueError(f"unknown injection {injection!r}")

    ou = ou[:, n_vars * lag:]
    ou = (ou.T / ou[:, 0]).T

    if drift:
        tt = np.arange(ou.shape[1]) / ou.shape[1]
        for j in range(n_vars):
            ou[j] += drift * float(np.std(ou[j])) * tt

    if rw:
        for j in range(n_vars):
            w = np.cumsum(np.random.normal(size=ou.shape[1]))
            w = (w - w.mean()) / (w.std() + 1e-12)
            ou[j] += rw * float(np.std(ou[j])) * w

    return dict(causal_matrix=causal_matrix, strength_matrix=strength_matrix,
                lag_matrix=lag_matrix, process=ou)
