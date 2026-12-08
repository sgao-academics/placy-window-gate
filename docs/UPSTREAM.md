# The reference implementation

The paper examines the method and code released with

> M. Tusoni, G. Masi, A. Coletta, A. Glielmo, V. Arrigoni, N. Bartolini,
> *Robust Causal Discovery in Real-World Time Series with Power-Laws*,
> ICML 2026. arXiv:2507.12257.

Repository: <https://github.com/matteotusoni/PLACy>
Commit used here: `30887878906911a13bbf57cb0d8ae9cd7001f4ec` (`main`)

## What is vendored, and why

`third_party/placy/src/` contains an **unmodified** copy of four files:

| file | role |
|:--|:--|
| `data/ou_process.py` | the generator examined here |
| `causal_discovery/placy.py` | the spectral branch (PLACy) |
| `causal_discovery/granger.py` | the time-domain branch |
| `analysis/fft_with_fit.py` | per-window log-log spectral fit |

They are vendored rather than installed because the drivers import them as
top-level packages (`from data.ou_process import ou_process`), which is how the
released `src/` tree is laid out. The PyPI package exposes a different layout
(`placy.*`) and does not include the generator entry point used here.

The files are byte-identical to the upstream commit. Empty `__init__.py` files were
added so the three directories import as packages under any Python 3 version; no
other change was made.

Licence: MIT, copyright (c) 2025 Matteo Tusoni. The original licence text is kept
at `third_party/placy/LICENSE`; see also `third_party/placy/NOTICE.md`.

## Divergences between the paper text and the code defaults

Reproducing the published cells required resolving three discrepancies. All
experiments here use the **code** defaults; the paper reports them in section II-B
and the supplement tabulates them in Table S1.

| setting | paper text | entry script | used here |
|:--|:--|:--|:--|
| correlation time `tau_c` | 0.5 | 5.0 | 5.0 |
| edge probability `p_e` | 0.3 | 0.5 | 0.5 |
| injection point | inside Eq. (1) | after the recursion | after |

The third is decisive. With the coupling injected inside the recursion the spectral
branch drops to F1 = 0.13 at `C = 0.5`, against 0.74 with post-hoc injection. With
the code defaults the two reference cells are reproduced to within 0.02 (0.16 and
0.74 against published 0.14 and 0.73).

## Using a different checkout

Set `PLACY_UPSTREAM` to the directory that contains `data/`, `causal_discovery/`
and `analysis/`, for example

```bash
export PLACY_UPSTREAM=$HOME/src/PLACy/src
```

`paths.add_import_paths()` prepends it to `sys.path`, so no installation step is
needed. `tools/check_numbers.py` does not use it at all.
