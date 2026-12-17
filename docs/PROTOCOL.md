# Protocol and metric definitions

One page of definitions, so that the numbers in `results/` can be read without the
manuscript at hand.

## Generator

Discretized Ornstein-Uhlenbeck dynamics driven by a mixture of white noise (scale
`sigma_g`) and power-law noise of exponent `beta` (scale `sigma_b`). A strictly
upper-triangular causal matrix with edge probability `p_e` carries coupling strength
`C` at lag `tau`. Coupling is injected **after** the noise process is realized:

```
x_j(t) <- x_j(t) + C * sgn(x_i(t - tau)) * |x_i(t - tau)|^gamma,   gamma = 1
```

Defaults unless stated otherwise: `N = 5`, `L = 5000`, `tau = 5`, `tau_c = 5.0`,
`p_e = 0.5`, `sigma_g = 1.0`, window length `l = 50`, stride `s = 1`.

Because `gamma = 1` the injection reduces to `C * x_i(t - tau)` and the system
stays linear, but with a lag. The closed-form Granger rate known for vector
Ornstein-Uhlenbeck processes is derived for lag-free dynamics and does not
accommodate finite lags, so the boundary reported here is measured rather than
derived.

**Two variances are turned up together by `sigma_b`.** It is the scale of the
colored component, not a color parameter: raising it also raises the total variance
of the series. The paper therefore says "the colored component" rather than "noise
color", and attributes the effect to the additional variance.

## Branches

| branch | statistic | reference |
|:--|:--|:--|
| time domain | Granger causality on raw levels, Wald test | `granger.py` |
| spectral | slope `lambda` of a local log-log fit as the tested quantity, intercept `a` of the source as a covariate | `placy.py` |

Both choose their autoregressive order by AIC within 1-10 and test at the same
nominal level, so neither is handed the true lag of 5.

Note the column order in the spectral test: `fft_with_fit` appends the slope first,
so `data_freq[2i]` is `lambda_i` and `data_freq[2*i + 1]` is `a_i`. The tested
variable is the slope of the **caused** variable; the intercept enters only through
the causing variable.

## Metrics

- **F1** over all `N(N-1)` ordered pairs against the true causal matrix.
- **det** (detection rate): fraction of ordered pairs predicted as edges,
  `(tp + fp) / (N(N-1))`. At `C = 0` this is the false-positive rate, because the
  data then carry no effect anywhere.
- **fpr**: false-positive rate over the off-diagonal non-edge pairs only,
  `fp / (N(N-1) - #edges)`. At `C = 0` it agrees with `det` to within 0.007 at
  every level, since every pair is null there.
- **TNR / TPR** at a fixed nominal level, computed from the truth matrix.
- **Response-to-noise ratio** of a channel: `|delta| / sigma`, where `delta` is the
  mean change of the per-window estimate between the pre- and post-injection
  trajectory of one realization and `sigma` is the median window-fit standard error.
  Two distinct ratios appear in the paper and must not be conflated:
  `Delta a / Delta lambda` (amplitude ratio, 62 at `C = 0.05`) and the ratio of the
  two response-to-noise ratios (44-78 under white noise, 84-121 under colored).

## Boundary and gate

- `C*` is the zero of `delta(C) = F1_spectral - F1_time`, found by piecewise-linear
  interpolation between grid points, with a 1000-sample bootstrap over seeds.
- Cells are compared with a Wilcoxon signed-rank test on seed-paired differences;
  a winner is claimed only when those differences are significant at 0.05.
- The gate admits the spectral branch if and only if `det_S >= 1/N` and
  `det_T > det_S`. No parameter is fitted. The first condition is a sparsity prior
  (one incoming edge per node on average); the second takes the more conservative
  branch when both are viable.

## Calibration

At `C = 0` the coupling is switched off, so all `N(N-1)` ordered pairs are null and
every rejection is false. Each cell is 20 seeds x 20 ordered pairs = 400 tests, so
the resolution of the empirical rate is 1/400. Eight nominal levels are recorded:
0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2.

The calibration harness covers `C` in {0, 0.2, 0.5}; the false-positive rate is not
measured inside the boundary region.
