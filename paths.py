"""Repository-wide path resolution.

Every path is resolved relative to the repository root, so the package runs from
any checkout and on any operating system. The reference implementation is
expected under ``third_party/placy/src`` (see ``docs/UPSTREAM.md``); set the
environment variable ``PLACY_UPSTREAM`` to point somewhere else.

Layout
------
results/    per-seed records and the aggregates used in the paper
data/       the small built arrays for the river experiment
logs/       run logs (created on demand)
experiments/  the six run drivers
analysis/   aggregation and statistics
tools/      table generation and the numeric checks
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

UPSTREAM = os.environ.get(
    "PLACY_UPSTREAM", os.path.join(ROOT, "third_party", "placy", "src"))

RESULTS = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
LOGS = os.path.join(ROOT, "logs")


def ensure_dirs():
    """Create the writable directories the drivers expect."""
    for d in (RESULTS, LOGS):
        os.makedirs(d, exist_ok=True)


def log_path(name):
    """Path of a run log; the caller owns the file handle."""
    ensure_dirs()
    return os.path.join(LOGS, name)


def add_import_paths(here=None):
    """Put the reference implementation and this package on sys.path.

    ``here`` is the directory of the calling script, so that sibling modules
    (gatelib, pvals, featlib) import without packaging.
    """
    import sys
    here = here or os.path.dirname(os.path.abspath(__file__))
    for p in (here, UPSTREAM):
        if p not in sys.path:
            sys.path.insert(0, p)
    return UPSTREAM
