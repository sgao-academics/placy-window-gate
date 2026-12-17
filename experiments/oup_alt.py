"""Generator variants that probe the assumptions outside the released one.

``oup_det`` is the released generator with the colored component seeded, and it is
what every number in the paper comes from.  This module reuses its arithmetic line
for line and adds three switches that the released generator does not have:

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

With ``injection="additive"`` and ``noise_exponents=None`` the output is bit-identical
to ``oup_det.ou_process_det`` (checked in ``run_gen.py`` smoke test).
"""
import numpy as np
import colorednoise as cn


def ou_process_alt(n_vars, length, prob_edge, lag, causal_strength,
                   post_causality=True, σ_g=0.5, σ_b=0.0, tau_c=1 / 0.7,
                   noise_exponent=2, decay_exponent=1, causal_exponent=1,
                   dt=0.01, stationary=True, rng_seed=0,
                   injection="additive", noise_exponents=None):
    """The released generator plus multiplicative injection / per-variable exponent."""
    causal_matrix = np.triu((np.random.rand(n_vars, n_vars) < prob_edge).astype(int), k=1)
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

    if post_causality:
        for i, j in zip(*np.where(causal_matrix == 1)):
            lag_idx = lag_matrix[i, j]
            if 0 < lag_idx < length:
                g = np.sign(ou[i, :-lag_idx]) * np.power(np.abs(ou[i, :-lag_idx]),
                                                          causal_exponent)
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

    return dict(causal_matrix=causal_matrix, strength_matrix=strength_matrix,
                lag_matrix=lag_matrix, process=ou)
