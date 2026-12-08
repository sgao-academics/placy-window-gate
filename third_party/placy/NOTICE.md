# Third-party code

`src/` contains an unmodified copy of four files from the reference implementation
examined by this paper.

Upstream: <https://github.com/matteotusoni/PLACy>
Commit:   `30887878906911a13bbf57cb0d8ae9cd7001f4ec`

| file | upstream path |
|:--|:--|
| `src/data/ou_process.py` | `src/data/ou_process.py` |
| `src/causal_discovery/placy.py` | `src/causal_discovery/placy.py` |
| `src/causal_discovery/granger.py` | `src/causal_discovery/granger.py` |
| `src/analysis/fft_with_fit.py` | `src/analysis/fft_with_fit.py` |

## Modifications

None to the four files above. Empty `__init__.py` files were added to `src/`,
`src/data/`, `src/causal_discovery/` and `src/analysis/` so that the directories
import as packages on any Python 3 version. No other file was added or changed.

## Licence

MIT, copyright (c) 2025 Matteo Tusoni. The full text is in `LICENSE` in this
directory.

## Citation

> M. Tusoni, G. Masi, A. Coletta, A. Glielmo, V. Arrigoni, N. Bartolini,
> *Robust Causal Discovery in Real-World Time Series with Power-Laws*,
> ICML 2026. arXiv:2507.12257.
