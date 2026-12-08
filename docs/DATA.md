# Real data: the Danube chain

## Source

CausalRivers, the time-series causal discovery benchmark built from German river
networks:

> G. Stein, M. Shadaydeh, J. Blunk, N. Penzel, J. Denzler,
> *CausalRivers: Scaling up Benchmarking of Causal Discovery for Real-World
> Time-Series*, ICLR 2025.

The benchmark provides 494 gauging stations in Bavaria with 15-minute discharge
records for 2019-2023, together with the river network as a directed graph. The
ground truth is the topology itself: an edge runs from the upstream station to the
downstream one.

## What is in `data/rivers/`

| file | content |
|:--|:--|
| `rivers_proc.npy` | `(8, 1826)` float array, daily mean discharge, eight stations |
| `rivers_truth.npy` | `(8, 8)` int adjacency, upstream to downstream, 7 edges |
| `rivers_meta.txt` | station ids, river names, shape, edge count |

The eight stations, in the order of the rows (all on or feeding the Danube):

| row | station id | river |
|:--|:--|:--|
| 0 | 1156 | Ödbach |
| 1 | 129 | Donau |
| 2 | 128 | Donau |
| 3 | 130 | Donau |
| 4 | 318 | Hengersberger Ohe |
| 5 | 356 | Isar |
| 6 | 415 | Kollbach |
| 7 | 231 | Gaißa |

The chain was selected by breadth-first expansion from a source node of the network,
requiring a connected eight-node subgraph with at least six internal edges; the
first such subgraph under a fixed seed is the one shipped here. Row order is the
expansion order, and the truth matrix follows it.

## Why 1826 days and not 15-minute data

The reference task in the source paper uses six variables at a coarse temporal
resolution. A like-for-like comparison is not possible — truth graph, variables and
aggregation all differ — so the paper does not attempt one. What the experiment
tests is the gate's decision on data it has never seen, at a resolution where the
spectral branch is known to have little to offer: daily means compress the
propagation lag to a day or less.

## Rebuilding

`tools/build_rivers.py` regenerates all three files from the raw release. It needs
the original archive, which is not redistributed here:

```bash
set RIVERS_SRC=D:\path\to\CausalRivers\real\product
python tools/build_rivers.py
```

Expected summary: 8 nodes, 7 truth edges, `(8, 1826)` array. The script reads only
the eight required columns from the 466 MB CSV and interpolates missing daily values
in both directions.

## Licence and attribution

The CausalRivers data are redistributed by their authors under their own terms; this
repository ships only the small derived arrays needed to rerun the experiment. Please
cite the benchmark paper if you use them.


# Real data: the AQI-36 network

The second real network of supplement S7. Hourly PM2.5 at 36 monitoring stations in
Beijing for one year (8,759 steps), released with

> X. Yi, J. Zheng, J. Zhang, J. Li, *ST-MVL: Filling Missing Values in Geo-Sensory Time
> Series Data*, IJCAI 2016.

This is the dataset the original study cites as AirQuality. It is not redistributed here,
because the archive is public and the built arrays follow from it in one step.

## Download and verify

The Microsoft endpoint returns 403 to a plain `urllib` request; a browser user agent gets
through:

```bash
curl -L -A "Mozilla/5.0" -o STMVL-Release.zip \
  https://www.microsoft.com/en-us/research/wp-content/uploads/2016/06/STMVL-Release.zip
```

| item | value |
|:--|:--|
| size | 1,029,253 B |
| SHA256 | `d238fb6a605ef43f96b4428df62ad0ae1e330230f5b1cba62888af7bae3f1700` |

## What is in `data/aqi/`

| file | content |
|:--|:--|
| `built/aqi_dist.npy` | `(36, 36)` haversine distance in km |
| `built/aqi_meta.json` | source, shape, missing fraction, zip checksum |

The series and the k-nearest-neighbour reference graphs are rebuilt by
`experiments/aqi/build_aqi.py`; `experiments/aqi/README.md` carries the full sequence.
13.25% of the raw entries are missing and are filled by linear interpolation in time with
edge holding, then each station is z-scored. Standardisation changes neither test (the
VAR Wald statistic is invariant to a per-column rescaling; the measured drift is 2.0e-7
with identical decision masks), so it is applied once rather than swept.

## Licence and attribution

The AQI data are redistributed by their authors under their own terms; this repository
ships only the derived distance graph. Cite the ST-MVL paper if you use them.


## Missing data: the two files, and what we do with each

The archive ships two versions of the same series, and the second is the imputation test
set of the original benchmark:

| file | missing | role |
|:--|--:|:--|
| `pm25_ground.txt` | 13.2470% | the primary arm (z-score, log, differencing, diurnal removal) |
| `pm25_missing.txt` | 24.5804% | the same series with a further 11.33% masked |

The second is a **strict superset** of the first: no entry masked in `pm25_missing.txt` is
observed in `pm25_ground.txt`, and 75.4196% of entries are observed in both. On those
entries the two files are identical, so the pair isolates the mask and nothing else - which
is what makes the 2 (rate) x 3 (fill method) grid in supplement S7 interpretable.

Three fill methods are applied to each rate by `experiments/aqi/build_missing_variants.py`:

| method | what it does | artefacts |
|:--|:--|:--|
| linear interpolation | `np.interp` along time, edges held | 0.27% of entries in constant runs >= 24 h |
| forward fill | last observation carried forward, leading gap back-filled | 7.26%, worst run 526 h |
| MICE | `IterativeImputer`, Bayesian ridge, one model per station, 400 iterations | 0.59%, worst run 26 h |

MICE deserves one sentence of warning: it predicts each gap from the **concurrent** readings
of the other 35 stations, so it can put cross-station structure into the series that was
never observed. For a method whose task is to recover cross-station coupling that makes it a
generous arm, not a neutral one. It is also not a time-series interpolator - it never looks
at a station's own past - which is why it is paired with the two temporal fills above rather
than used alone.

Convergence: the conditional-mean fits stop at 281 and 297 iterations of the 400 allowed.
Doubling the budget from 100 to 250 moves the imputed values by 0.09 ug/m3 on average
(0.12% of the observed sd of 80.53), so the arm is reported at 400 and `m20mice_i100` is
kept as a budget-sensitivity control rather than the budget being asserted sufficient.

Posterior draws (`m20mice_r1`, `m20mice_r2`, seeds 101 and 102) overshoot below zero on
9.5% of the imputed entries, a consequence of sampling a Gaussian posterior near the
instrument floor. They are used only to report imputation uncertainty and are not clipped:
clipping would pile mass on zero and change the variance, which would be a bigger distortion
than the overshoot it removes.
