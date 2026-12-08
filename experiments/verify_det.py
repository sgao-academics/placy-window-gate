"""Three assertions about the deterministic generator.

1. At sigma_b = 0 it is bit-identical to the released ``ou_process``.
2. At sigma_b = 1 two calls at the same seed give the same series, in this process
   and across processes.
3. At sigma_b = 1 a different ``rng_seed`` gives a different series, so the seed is
   actually driving the colored draw.

Run: python experiments/verify_det.py
"""
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths                                # noqa: E402

paths.add_import_paths(os.path.dirname(os.path.abspath(__file__)))

from oup_det import ou_process_det          # noqa: E402

N, L, LAG = 5, 5000, 5
KW = dict(n_vars=N, length=L, prob_edge=0.5, lag=LAG, causal_strength=0.3,
          post_causality=True, σ_g=1.0, tau_c=5.0, stationary=True)


def draw(sb, seed, rng_seed=None):
    np.random.seed(seed)
    return ou_process_det(σ_b=sb, rng_seed=seed if rng_seed is None else rng_seed,
                          **KW)


def digest(a):
    return f'{a.sum():.12f}/{np.abs(a).max():.12f}'


if '--child' in sys.argv:
    print(digest(draw(1.0, 10000)['process']))
    sys.exit(0)

bad = 0

from data.ou_process import ou_process      # noqa: E402

np.random.seed(10000)
ref = ou_process(σ_b=0.0, **KW)
d = draw(0.0, 10000)
eq = np.array_equal(ref['process'], d['process'])
print(f'1. sigma_b=0 equals the release: {eq} '
      f'(max|d| = {np.abs(ref["process"] - d["process"]).max():.3e})')
bad += (not eq)

a = draw(1.0, 10000)['process']
b = draw(1.0, 10000)['process']
same = np.array_equal(a, b)
print(f'2. sigma_b=1, same seed, same series: {same} '
      f'(max|d| = {np.abs(a - b).max():.3e})')
bad += (not same)

out = subprocess.run([sys.executable, os.path.abspath(__file__), '--child'],
                     capture_output=True, text=True)
cross = out.stdout.strip()
print(f'3. same series in a fresh process: {cross == digest(a)}  ({cross})')
bad += (cross != digest(a))

c = draw(1.0, 10000, rng_seed=20000)['process']
differs = not np.array_equal(a, c)
print(f'4. a different rng_seed changes the series: {differs} '
      f'(max|d| = {np.abs(a - c).max():.3e})')
bad += (not differs)

print('PASS' if bad == 0 else f'{bad} CHECK(S) FAILED')
sys.exit(1 if bad else 0)
