# Spectral features have a usable domain

Reproduction package for the paper *Spectral Features Have a Usable Domain: A
Detectability Boundary and a Parameter-Free Gate for Time-Series Causal Discovery*.

The paper measures where a published spectral causal discovery method is usable,
on its own generator and its own reference implementation, and turns the answer
into a rule for choosing the branch at test time. Three questions are answered
with controlled experiments: where, in terms of coupling strength, the spectral
branch stops winning; what mechanism puts the boundary there; and how to pick the
branch from the outputs alone, with no fitted parameter.

**Supplementary material:** [`supplement/supplementary.pdf`](supplement/supplementary.pdf)
— full phase diagram with specificity and sensitivity, per-edge channel responses,
the eight-level calibration grid, the gate's per-window log, the N=10 check, a second
real network of 36 air-quality stations with its reference graph swept, and notes on
the related work that did not fit in the paper.

Everything the paper reports can be recomputed from the records in `results/`:

```bash
python tools/check_numbers.py
```

The script recomputes each printed number from the per-seed records and diffs it
against the value in the manuscript, one line per number. It exits non-zero if any
check fails.

## Layout

```
paths.py            path resolution, no absolute paths anywhere
experiments/        the six run drivers and the shared libraries
  run_selector.py     phase diagram + gate candidates      -> Table I, Table III
  run_channel.py      channel analysis, four statistics     -> supplement S3
  run_response.py     per-edge intercept/slope response     -> Fig. 1(c), supp. S3
  run_fpr.py          calibration grid                      -> Fig. 2(a), supp. S4
  run_equiv.py        p-value reimplementation vs reference -> supp. S1
  run_nscaling.py     N=10 dimension check                  -> supp. S5
  run_real.py         CausalRivers Danube chain             -> Fig. 2(c), supp. S6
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
  score_aqi.py        AQI sweep: supplement Tables S10 and S11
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
python experiments/run_selector.py         # phase diagram, Table I and Table III
python analysis/analyze_phase.py           # paired tests and the bootstrap C*
python analysis/analyze_selector.py        # gate evaluation, Table II
python experiments/run_channel.py          # four test statistics
python experiments/run_response.py         # per-edge channel responses
python experiments/run_fpr.py              # calibration grid
python experiments/run_nscaling.py         # N = 10 check
python experiments/run_real.py             # Danube chain
```

`run_equiv.py` should be run first if you touch `pvals.py`: it checks that the
reimplementation reproduces the reference adjacency matrix at a fixed threshold.

## Three things worth knowing before you rerun anything

**1. The reference generator is not reproducible with colored noise.** The
colored component is drawn through a library call that, left at its default, seeds
itself from operating-system entropy, so a fixed NumPy seed does not fix the
trajectory. All runs here pass an explicit random state. Element-wise equality with
the released generator is therefore verified only at `sigma_b = 0`, the one regime
where equality is definable; there the maximum absolute difference is exactly zero.

**2. The injection must be applied in place, in upper-triangular order.** An edge
injected later can read a source column that an earlier edge has already modified.
Taking a snapshot of the trajectory before the injection loop gives a different
array and will not reproduce the reference. `run_response.py` records the increment
instead of snapshotting, which keeps the in-place semantics and still yields an
exact counterfactual.

**3. Setting `C = 0` does not empty the truth matrix.** The generator still marks
3-7 edges and only sets their strength to zero, so the data carry no effect
anywhere while the truth matrix stays non-empty. Two false-positive denominators
follow, and the paper reports detection rates over all `N(N-1)` ordered pairs
rather than rates over non-edge pairs alone. Both are in the records; see the
docstring of `experiments/run_fpr.py` and section S4 of the supplement for why the
first is the one quoted.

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
