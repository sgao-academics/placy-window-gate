"""Build the eight-station Danube chain used in the real-data section.

Input: the CausalRivers Bavarian release, which is not redistributed here because
it is large. Download it, then point ``RIVERS_SRC`` at the directory holding
``rivers_bavaria.p``, ``rivers_meta_bavaria.csv`` and
``rivers_ts_bavaria.csv``:

    set RIVERS_SRC=<your-root>\\CausalRivers\\real\\product      (cmd)
    export RIVERS_SRC=<your-root>/CausalRivers/real/product       (bash)

Output: ``data/rivers/rivers_proc.npy`` (8 x 1826), ``rivers_truth.npy`` and
``rivers_meta.txt``. These three are already in the repository, so this script only
needs to run if you want to rebuild them.

Why this chain rather than the six-variable Rivers task of the reference paper
-----------------------------------------------------------------------------
The reference task needs DWD precipitation series stitched in separately, and
precipitation does not follow a power law, so it says little about the question
here. CausalRivers supplies 494 gauging stations plus the river network as a
directed graph, so the ground truth is the hydrological topology: a physical,
checkable truth rather than a reference graph built from sensor distances.

Method
------
1. Take a connected eight-node subgraph by breadth-first expansion from a source
   node, requiring at least `n_target - 2` edges inside the subgraph.
2. Read only those eight columns from the 466 MB CSV (reading it whole does not fit
   in memory) and aggregate 15-minute discharge to daily means, then interpolate
   gaps in both directions.
3. Store the (N, T) array, the upper-to-downstream truth matrix, and the metadata.

Daily aggregation compresses the propagation lag to a day or less, which is the
regime where the spectral branch has least to offer. The reference paper reports a
one-day lag as well, so the aggregation is consistent with its protocol.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.environ.get("RIVERS_SRC", os.path.join(ROOT, "data", "rivers", "raw"))
OUT = os.path.join(ROOT, "data", "rivers")
LOG = os.path.join(ROOT, "logs", "build_rivers.log")
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.dirname(LOG), exist_ok=True)
_fh = open(LOG, "w", encoding="utf-8")


def log(m):
    _fh.write(str(m) + "\n")
    _fh.flush()


def pick_subgraph(g, n_target=8, seed=0):
    """Breadth-first expansion from a source node until n_target connected nodes."""
    rng = np.random.default_rng(seed)
    sources = [v for v in g.nodes if g.in_degree(v) == 0]
    rng.shuffle(sources)
    best = None
    for s in sources[:200]:
        order, seen = [s], {s}
        i = 0
        while i < len(order) and len(order) < n_target:
            for w in list(g.successors(order[i])) + list(g.predecessors(order[i])):
                if w not in seen:
                    seen.add(w)
                    order.append(w)
                    if len(order) >= n_target:
                        break
            i += 1
        if len(order) < n_target:
            continue
        sub = g.subgraph(order)
        n_e = sub.number_of_edges()
        if n_e >= n_target - 2:
            best = (order, sub, n_e)
            break
    return best


def main():
    with open(os.path.join(SRC, "rivers_bavaria.p"), "rb") as f:
        g = pickle.load(f)
    meta = pd.read_csv(os.path.join(SRC, "rivers_meta_bavaria.csv"))
    log(f"graph nodes={g.number_of_nodes()} edges={g.number_of_edges()}")

    order, sub, n_e = pick_subgraph(g, 8, seed=0)
    log(f"subgraph nodes={len(order)} edges={n_e} ids={order}")
    log("rivers: " + ", ".join(str(meta.loc[meta["ID"] == v, "R"].values[:1])
                               for v in order))

    idx2pos = {v: i for i, v in enumerate(order)}
    truth = np.zeros((len(order), len(order)), dtype=int)
    for u, v in sub.edges():
        truth[idx2pos[u], idx2pos[v]] = 1
    log(f"truth edges={int(truth.sum())} (upstream -> downstream)")

    cols = ["datetime"] + [str(v) for v in order]
    df = pd.read_csv(os.path.join(SRC, "rivers_ts_bavaria.csv"),
                     usecols=cols, parse_dates=["datetime"])
    log(f"raw rows={len(df)} span={df['datetime'].iloc[0]} .. {df['datetime'].iloc[-1]}")
    vals = df[list(map(str, order))].apply(pd.to_numeric, errors="coerce")
    log("missing per col: " + ", ".join(f"{c}:{vals[c].isna().mean():.3f}" for c in vals))

    daily = vals.set_index(df["datetime"]).resample("D").mean()
    daily = daily.interpolate(limit_direction="both")
    log(f"daily rows={len(daily)}")

    proc = daily.to_numpy(dtype=float).T          # (N, T)
    np.save(os.path.join(OUT, "rivers_proc.npy"), proc)
    np.save(os.path.join(OUT, "rivers_truth.npy"), truth)
    with open(os.path.join(OUT, "rivers_meta.txt"), "w", encoding="utf-8") as f:
        f.write(f"nodes={order}\n")
        f.write("rivers=" + ",".join(str(meta.loc[meta["ID"] == v, "R"].values[:1])
                                     for v in order) + "\n")
        f.write(f"shape={proc.shape}\n")
        f.write(f"edges={int(truth.sum())}\n")
    log(f"saved proc {proc.shape} truth {truth.shape} -> {OUT}")


if __name__ == "__main__":
    main()
    _fh.close()
