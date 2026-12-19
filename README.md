# A detectability boundary for spectral causal discovery

Reproduction package for the paper *A Detectability Boundary and a Parameter-Free
Gate for Spectral Causal Discovery in Time Series*.

The paper measures where a published spectral causal discovery method is usable,
on its own generator and its own reference implementation, and turns the answer
into a rule for choosing the branch at test time. Three questions are answered
with controlled experiments: where, in terms of coupling strength, the spectral
branch stops winning; what mechanism puts the boundary there; and how to pick the
branch from the outputs alone, with no fitted parameter.

**Supplementary material:** [`supplement/supplementary.pdf`](supplement/supplementary.pdf)
— full phase diagram with specificity and sensitivity, per-edge channel responses,
the eight-level calibration grid, the gate's per-window log, the N=10 check, a second
real network of 36 air-quality stations with its reference graph swept, the generator
variants (S10), the Benjamini--Hochberg control (S11), the design probes — non-stationary
records, non-linear sources, a second generator family, topology, the N=20 check, the
40-seed refit (S12) — multiplicity on the calibration grid and the river windows (S13),
the gate replayed on the air-quality network (S14), the stride sweep of the calibration
grid that measures what the window overlap does to the level (S15), and notes on the
related work that did not fit in the paper.

Everything the paper reports can be recomputed from the records in `results/`:

```bash
python tools/check_numbers.py
```

The script recomputes each printed number from the per-seed records and diffs it
against the value in the manuscript, one line per number. It exits non-zero if any
check fails. The current manuscript and supplement pass 276/276.

The implementation claim in Section III can be repeated on your own machine:

```bash
python tools/bench_features.py
```

It times the reference's per-window `curve_fit` against the closed-form solve in
`experiments/featlib.py` on the same series, reports the largest disagreement in the
slope and intercept, and prints the machine it ran on. The agreement is a property of
the arithmetic and reproduces everywhere; the speed ratio is hardware dependent, and
the paper quotes 241x on one core of the machine used for the experiments.

## Layout

```
paths.py            path resolution, no absolute paths anywhere
experiments/        the run drivers and the shared libraries
  oup_det.py          the reference generator with the colored draw seeded
  verify_det.py       asserts oup_det == release at sigma_b=0, and determinism
  run_selector.py     phase diagram + gate candidates      -> Table 1, supplement S2/S5
  run_channel.py      channel analysis, four statistics     -> supplement S3
  run_response.py     per-edge intercept/slope response     -> Fig. 2(c), supp. S3
  run_fpr.py          calibration grid                      -> Fig. 3(a), supp. S4
  run_stride_calibration.py  the same grid at strides 1..50 -> supp. S15, Tables S24-S26
  run_equiv.py        p-value reimplementation vs reference -> supp. S9, Table S15
  run_bh.py           BH-controlled phase diagram, 192 seeds  -> supp. S11, Table S17
  run_gen.py          seven generator variants, 1,056 runs    -> supp. S10, Table S16
  run_len.py          series length 2500 and 10000, 384 runs  -> supp. S10
  run_r3.py           design probes, 2,720 runs: non-stationary records,
                      non-linear sources, AR(2)/FFT dynamics, ring/chain
                      topology, extended coupling grid, N=20, 40 seeds
                                                              -> supp. S12, Tables S18-S21
  gen_family.py       coupled AR(2)/VAR(2) and spectrum-first generators
  analyze_r3.py       per-variant crossings, bootstrap, Wilcoxon  -> supp. S12
  run_bh_calib.py     BH on the calibration grid (6 cells x 20 seeds) -> supp. S13, Table S22
  run_bh_rivers.py    BH on the twelve Danube windows          -> supp. S13
  oup_alt.py          generator with multiplicative injection, per-variable exponent,
                      mid-record breaks, trends, unit root, ring/chain topology
  run_nscaling.py     N=10 dimension check, two seeds        -> supp. S5
  run_response_ext.py channel response, 12 realizations      -> supp. S3 (sd column)
  run_nscaling_ext.py N=10 check, 12 seeds per cell          -> supp. S5
  run_selector_ext.py five couplings absent from the grid    -> supp. S5, Table S11 (out of sample)
  run_real.py         CausalRivers Danube chain             -> Fig. 3(c), supp. S6
  aqi/run_aqi.py      AQI-36, 36 stations, swept graph      -> supp. S7, Fig. S1
  aqi/build_missing_variants.py
                      missing-data arms: 2 rates x interp / forward fill / MICE
                                                           -> supp. S7
  gatelib.py          null-corrected gate statistic
  featlib.py          vectorized spectral features with standard errors
  pvals.py            continuous p-values for both branches
analysis/           statistics over the records
  analyze_phase.py    per-cell Wilcoxon tests and the bootstrap C* interval
  analyze_selector.py gate evaluation and the leave-one-C-out threshold
tools/
  check_numbers.py    recompute and diff every number in the paper
  score_aqi.py        AQI sweep: supplement Tables S13 and S14
  score_aqi_gate.py   gate replayed on the 17 AQI-36 windows  -> supp. S14, Table S23
results/            per-seed records and aggregates (input to the checks)
results/aqi/        the 21 AQI configurations: p-value matrices and per-window records
                    (input to score_aqi.py, so the AQI tables need no rerun)
data/rivers/        the built arrays for the river experiment
data/aqi/           AQI distance graph (the series rebuild from the source zip)
third_party/placy/  unmodified copy of the reference implementation (MIT)
supplement/         the supplementary material (PDF and source)
docs/               protocol, data provenance, upstream notes
```

## Setup

The drivers need `numpy`, `scipy`, `statsmodels` and `colorednoise`. The recorded
runs used Python 3.12.13 with the exact versions below; nothing in the code is
version-specific beyond the floor of the dependencies:

```bash
pip install -r requirements.txt
```

The reference implementation is vendored under `third_party/placy/src` as an
unmodified copy of
[matteotusoni/PLACy](https://github.com/matteotusoni/PLACy) at commit
`308878789` (see `docs/UPSTREAM.md`). Nothing needs to be installed for it: the
drivers add that directory to `sys.path`. To use a different checkout, set

```bash
export PLACY_UPSTREAM=<your-root>/PLACy/src      # bash
set PLACY_UPSTREAM=<your-root>\PLACy\src         # cmd
```

Running the checks needs no reference implementation at all; only the records.

## Reproducing an experiment

Each driver is standalone and writes into `results/`. They are not fast: the phase
diagram alone is 16 cells x 12 seeds with a spectral fit on every sliding window.
The order below is the order of the paper's sections.

```bash
python experiments/verify_det.py           # generator: seeded copy vs release
python experiments/run_selector.py         # phase diagram, Table I
python analysis/analyze_phase.py           # paired tests and the bootstrap C*
python analysis/analyze_selector.py        # gate evaluation, Table 1
python experiments/run_channel.py          # four test statistics
python experiments/run_response.py         # per-edge channel responses
python experiments/run_fpr.py              # calibration grid
python experiments/run_stride_calibration.py   # the same grid at strides 1..50 (supp. S15)
python experiments/run_nscaling.py         # N = 10 check, 2 seeds
python experiments/run_nscaling_ext.py     # N = 10 check, 12 seeds (the paper's count)
python experiments/run_response_ext.py     # channel response over 12 realizations
python experiments/run_selector_ext.py     # the frozen rule on unseen couplings
python experiments/run_real.py             # Danube chain
python experiments/run_bh.py               # Benjamini-Hochberg phase diagram (supp. S11)
python experiments/run_gen.py              # generator variants (supp. S10)
python experiments/run_len.py              # series length 2500 / 10000 (supp. S10)
python experiments/run_r3.py               # design probes (supp. S12)
python experiments/analyze_r3.py           # crossings per variant (supp. S12)
python experiments/run_bh_calib.py         # BH on the calibration grid (supp. S13)
python experiments/run_bh_rivers.py        # BH on the Danube windows (supp. S13)
python tools/score_aqi_gate.py             # gate replayed on AQI-36 (supp. S14)
```

`run_r3.py` takes the longest of these and writes one JSON line per run, so an
interrupted run can be resumed; `results/e11_rows.jsonl` is its row-level record
(2,720 runs) and `results/e11_summary.json` the per-variant table. `score_aqi_gate.py`
reads the stored AQI p-value matrices in `results/aqi/` and runs no model.

`run_equiv.py` should be run first if you touch `pvals.py`: it checks that the
reimplementation reproduces the reference adjacency matrix at a fixed threshold.

## Three things worth knowing before you rerun anything

**1. The reference generator is not reproducible with colored noise.** The
colored component is drawn through a library call that, left at its default, seeds
itself from operating-system entropy, so a fixed NumPy seed does not fix the
trajectory: two calls at one seed differ by up to 279 in level, and the time-domain
TNR at `C = 0.2` under colored noise moves between 0.25 and 0.65 across draws.
Every synthetic number in the paper therefore comes from `experiments/oup_det.py`,
a line-for-line copy of the reference that passes one explicit state per variable.
At `sigma_b = 0` the two are bit-identical, which is why every white-noise column
equals what the released code produces; `experiments/verify_det.py` asserts that,
plus determinism at `sigma_b > 0`.

**2. The injection must be applied in place, in upper-triangular order.** An edge
injected later can read a source column that an earlier edge has already modified.
Taking a snapshot of the trajectory before the injection loop gives a different
array and will not reproduce the reference. `run_response.py` records the increment
instead of snapshotting, which keeps the in-place semantics and still yields an
exact counterfactual.

**3. Setting `C = 0` does not empty the truth matrix.** The generator still marks
3-7 edges and only sets their strength to zero, so the data carry no effect
anywhere while the truth matrix stays non-empty. The paper reports the false
positive rate over all `N(N-1)` ordered pairs (`det_*`); the rate over the
off-diagonal non-edge pairs (`fpr_*`) agrees with it to within 0.007 at every
level, since every pair is null there. Both are in the records; see the
docstring of `experiments/run_fpr.py` and section S4 of the supplement.

## Provenance

- `data/rivers/` holds the built arrays for the Danube chain, derived from the
  CausalRivers release; `docs/DATA.md` records which files and how.
- `third_party/placy/` is an unmodified copy of four files from the reference
  implementation, kept under its MIT licence with the original copyright notice.
  See `third_party/placy/NOTICE.md`.
- The recorded runs were made on Windows with Python 3.12.13 and the versions in
  `requirements.txt`.

## Licence

The code in this repository is released under the MIT licence (`LICENSE`). The
vendored files in `third_party/placy/` remain under their original MIT licence and
copyright, held by their authors.


## Window-length sweep (Table S3)

`experiments/run_lsweep_c04.py` generates the `C = 0.4` pair of columns; the other
three columns come from the same generator and seeds and are stored in
`results/e1_lsweep.json`.  The `C = 0.4` cell was added in revision because it is
the cell nearest the crossing, and its sign flips across windows in both noise
colours, which is what a cell sitting on the crossing should look like.


## What the extra runs settle

Three checks were added after review, all of them cheap and all of them answering a
specific objection rather than adding coverage:

- **The channel response, over twelve realizations** (`run_response_ext.py`). The
  headline shift used to come from four realizations pooled. Twelve gives the same
  direction with a spread attached, which is what the table now prints in
  parentheses. The generator draws one coloured series *per variable*; sharing a
  single state across the five suppresses the effect by an order of magnitude, so
  the sd column only reproduces when that detail is right.
- **The N=10 check on twelve seeds** (`run_nscaling_ext.py`). On two seeds the one
  disagreement sat exactly on the `1/N` cut, which is a coin landing on its edge
  rather than a result. Twelve seeds resolve the cell and the rule is right in all
  six.
- **The frozen rule on five couplings that appear nowhere in the grid that set the
  threshold** (`run_selector_ext.py`): 0.15, 0.35, 0.45, 0.70, 0.80, both colours,
  twelve seeds each. Eight of ten cells and 103 of 120 seed-level decisions, with
  both misses on the boundary — one clears the cut by 0.008, the other is an exact
  tie in the edge count. This is a sanity check, not a second confirmatory test:
  the confirmatory result is the 15 of 16 cells in the paper.

`tools/check_numbers.py` covers all three, so a change in the paper that these runs
do not support fails the check.

## What the design probes settle (S12–S14)

A second round left the released generator and changed the design, one change at a
time, on the reference sixteen-cell / twelve-seed design unless the variant says
otherwise (`run_r3.py`, 2,720 runs; with S10 the two rounds add 4,160 runs and bring
the synthetic total to 6,104):

- **Non-stationarity.** A coupling switched on at mid-record moves the crossing to
  0.59/0.44 and the gate is right in all 16 cells; switched off, the white-noise
  difference stays negative at every coupling and the colored crossing moves to 0.89.
  Linear trends of 1 and 2 sd per variable shift the crossing by at most 0.03. A
  unit-root component removes the crossing in both colours (time branch ahead
  throughout).
- **Non-linear sources.** `tanh x` gives 0.94 white / no crossing colored; `x^2` gives
  0.17 white / colored positive throughout; `sgn x` keeps the time branch ahead and
  its `C = 1` cell is degenerate in all 24 seeds (zero factor zeroes the target), so
  the cell is reported as not evaluable rather than patched (gate 13/14).
- **A second generator family.** Coupled AR(2)/VAR(2) gives 0.41/0.46; a spectrum-first
  Gaussian with no recursion gives 0.54/0.41.
- **Topology.** A directed ring (5 edges) gives 0.49/0.39 and a chain (4 edges)
  0.47/0.34.
- **Coupling range.** `C = 0.02, 1.5, 2.0` leave both crossings in place (0.411/0.394,
  gate 21/22); the colored lead peaks at `C = 1.0` and declines.
- **Seed block.** 40 seeds move the crossings to 0.423/0.427, colour difference
  −0.004 [−0.048, 0.059]; the white lead at `C = 0.5` falls from 0.14 to 0.06 and the
  colored `C = 0.4` cell turns from +0.010 to −0.045. The boundary stands; the size of
  the lead does not.
- **Where the rule fails.** At `N = 20` the `1/N = 0.05` prior is vacuous (det_S runs
  0.054–0.659) and the rule returns the spectral branch in all twelve cells, right in
  five. The same failure in its extreme form is the AQI-36 replay (`score_aqi_gate.py`):
  det_T = 0.827 and det_S = 0.408 in all 17 windows, right 17/17 at density 0.04 and
  0/17 from density 0.42 on.
- **Multiplicity where per-test decisions remained.** BH at `q = α` leaves the
  calibration failure intact (colored `C = 0`, time domain, α = 0.001: 0.305 per-test
  to 0.280 under BH) and raises the true-negative rate in every cell but one; on the
  Danube windows it narrows the gate's loss against always-time from 0.020 to 0.012.

Across the twelve design variants the gate is right in 174 of the 190 evaluable
cells.
