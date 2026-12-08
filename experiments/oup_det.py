"""The reference generator, with the colored component made deterministic.

Why this module exists
----------------------
``third_party/placy/src/data/ou_process.py`` draws the colored component with

    cn.powerlaw_psd_gaussian(noise_exponent, length)

and ``colorednoise`` builds its own ``numpy`` Generator from operating-system
entropy when ``random_state`` is None.  A fixed ``np.random.seed`` therefore does
*not* fix the series: two calls at the same seed differ by O(10^2) in levels, and
every quantity computed under ``sigma_b > 0`` changes with it.

This wrapper repeats the reference arithmetic line for line and passes an explicit
``random_state``.  At ``sigma_b = 0`` the injected term is multiplied by zero, so
the output is bit-identical to the reference; that equality is asserted by
``verify_det.py``.
"""
import numpy as np
import colorednoise as cn


def ou_process_det(n_vars, length, prob_edge, lag, causal_strength,
                   post_causality=False, σ_g=0.5, σ_b=0.0, tau_c=1 / 0.7,
                   noise_exponent=2, decay_exponent=1, causal_exponent=1,
                   dt=0.01, stationary=True, rng_seed=0):
    """Same as the reference ``ou_process``, with the colored draw seeded.

    ``rng_seed`` seeds the colored component; the white component and the truth
    matrix continue to come from the global ``numpy`` stream, in the reference
    order, so that a caller who sets ``np.random.seed(10000 + k)`` reproduces the
    white-noise cells exactly as before.
    """
    causal_matrix = np.triu((np.random.rand(n_vars, n_vars) < prob_edge).astype(int), k=1)
    strength_matrix = causal_strength * causal_matrix
    lag_matrix = lag * causal_matrix

    ou = np.ones((n_vars, length))
    if not stationary:
        ou *= 100

    η = np.random.normal(loc=0, scale=σ_g, size=(n_vars, length))
    η += np.asarray([cn.powerlaw_psd_gaussian(noise_exponent, length,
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
                ou[j, lag_idx:] += (strength_matrix[i, j] * np.sign(ou[i, :-lag_idx])
                                    * np.power(np.abs(ou[i, :-lag_idx]), causal_exponent))

    ou = ou[:, n_vars * lag:]
    ou = (ou.T / ou[:, 0]).T

    return dict(causal_matrix=causal_matrix, strength_matrix=strength_matrix,
                lag_matrix=lag_matrix, process=ou)
