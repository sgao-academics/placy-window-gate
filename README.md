# Where do power-law spectral features help?

Reproduction package for the paper *Where Do Power-Law Spectral Features Help? A
Detectability Boundary and a Parameter-Free Gate for Spectral Causal Discovery*.

The paper audits a published spectral causal discovery method on its own generator
and reference implementation. Three questions are asked and answered with
controlled experiments: where, in terms of coupling strength, the spectral branch
stops winning; what mechanism puts the boundary there; and whether the branch can
be chosen at test time from the outputs alone.

Everything the paper reports can be recomputed from the records in `results/`:

```bash
python tools/audit_numbers.py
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
  gatelib.py          null-corrected gate statistic
  featlib.py          vectorized spectral features with standard errors
  pvals.py            continuous p-values for both branches
analysis/           statistics over the records
  analyze_phase.py    per-cell Wilcoxon tests and the bootstrap C* interval
  analyze_selector.py gate evaluation and the leave-one-C-out threshold
tools/
  audit_numbers.py    recompute and diff every number in the paper
results/            per-seed records and aggregates (input to the audit)
data/rivers/        the built arrays for the river experiment
third_party/placy/  unmodified copy of the reference implementation (MIT)
supplement/         the supplementary material (PDF and source)
docs/               protocol, data provenance, upstream notes
```

## Setup

Python 3.10 or newer. The drivers need `numpy`, `scipy`, `statsmodels` and
`colorednoise`:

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

Running the audit needs no reference implementation at all; only the records.

## Reproducing an experiment

Each driver is standalone and writes into `results/`. They are not fast: the phase
diagram is 16 cells x 12 seeds with a spectral fit on every sliding window.

```bash
python experiments/run_selector.py     # ~1 h
python analysis/analyze_phase.py
python analysis/analyze_selector.py
python experiments/run_fpr.py          # ~1 h
python experiments/run_response.py
python experiments/run_nscaling.py
python experiments/run_real.py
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
- The experiments were run on Windows with Python 3.13; results do not depend on
  platform beyond floating-point associativity at the last digit.

## Licence

The code in this repository is released under the MIT licence (`LICENSE`). The
vendored files in `third_party/placy/` remain under their original MIT licence and
copyright, held by their authors.
