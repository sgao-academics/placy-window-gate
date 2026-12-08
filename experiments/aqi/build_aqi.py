# -*- coding: utf-8 -*-
"""Build the AQI-36 arrays used for the 6th experiment (real-data transfer, N=36).

Source
------
ST-MVL release (Yi et al., IJCAI 2016), the dataset cited as "AirQuality" in
arXiv:2507.12257.  File: Code/STMVL/SampleData/pm25_ground.txt
36 monitoring stations in Beijing, hourly PM2.5, 2014-05-01 .. 2015-04-30 (8760 steps).
SHA256 of the zip: d238fb6a605ef43f96b4428df62ad0ae1e330230f5b1cba62888af7bae3f1700

Graph
-----
The reference graph shipped with the published pipeline (gc_real.npy) is not part of any
public release, so it is rebuilt here from the station coordinates with an explicit rule:
stations are linked to their k nearest neighbours (symmetrised).  k is a declared
parameter, not a fitted one; k=1 is the primary setting and k=2,3 are the robustness sweep.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.environ.get('AQI_RAW', os.path.join(HERE, '_raw'))
OUT = os.environ.get('AQI_DATA', os.path.join(HERE, 'built'))
os.makedirs(OUT, exist_ok=True)


def load_series():
    import zipfile
    zp = os.path.join(RAW, 'STMVL-Release.zip')
    with zipfile.ZipFile(zp) as z:
        ground = z.read('Code/STMVL/SampleData/pm25_ground.txt').decode('utf-8', 'replace')
        latlng = z.read('Code/STMVL/SampleData/pm25_latlng.txt').decode('utf-8', 'replace')

    lines = ground.splitlines()
    header = lines[0].split(',')
    station_ids = header[1:]
    vals = np.full((len(lines) - 1, len(station_ids)), np.nan)
    for i, ln in enumerate(lines[1:]):
        parts = ln.split(',')
        for j, tok in enumerate(parts[1:]):
            if tok.strip():
                vals[i, j] = float(tok)

    coords = {}
    for ln in latlng.splitlines()[1:]:
        p = ln.split(',')
        if len(p) >= 3:
            coords[p[0]] = (float(p[1]), float(p[2]))
    return station_ids, vals, coords


def interpolate_missing(vals):
    """Linear interpolation in time, per station, then edge-hold for the tails."""
    out = vals.copy()
    n, m = out.shape
    x = np.arange(n)
    for j in range(m):
        col = out[:, j]
        good = ~np.isnan(col)
        if good.sum() < 2:
            continue
        col[~good] = np.interp(x[~good], x[good], col[good])
        out[:, j] = col
    return out


def haversine_matrix(coords, ids):
    lat = np.radians([coords[s][0] for s in ids])
    lon = np.radians([coords[s][1] for s in ids])
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlon / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def knn_graph(dist, k):
    """Symmetric k-nearest-neighbour graph, no self loops."""
    n = dist.shape[0]
    A = np.zeros((n, n), dtype=float)
    for i in range(n):
        order = np.argsort(dist[i])
        nb = [j for j in order if j != i][:k]
        A[i, nb] = 1.0
    A = ((A + A.T) > 0).astype(float)
    np.fill_diagonal(A, 0.0)
    return A


def main():
    ids, raw, coords = load_series()
    print('series', raw.shape, 'missing frac %.4f' % np.isnan(raw).mean())
    proc = interpolate_missing(raw)
    # standardise each station so the two branches see comparable scales
    sd = proc.std(axis=0, ddof=1)
    proc = (proc - proc.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    # store as (stations, time), the same convention as rivers_proc.npy
    proc = np.ascontiguousarray(proc.T)
    assert proc.shape[0] == len(ids) and proc.shape[1] > 1000, proc.shape
    print('proc stored as (stations, time) =', proc.shape)

    dist = haversine_matrix(coords, ids)
    print('distance km: min %.2f  median %.2f  max %.2f'
          % (dist[dist > 0].min(), np.median(dist[dist > 0]), dist.max()))

    np.save(os.path.join(OUT, 'aqi_proc.npy'), proc)
    np.save(os.path.join(OUT, 'aqi_dist.npy'), dist)
    for k in (1, 2, 3):
        G = knn_graph(dist, k)
        np.save(os.path.join(OUT, f'aqi_truth_k{k}.npy'), G)
        print(f'k={k}: {int(G.sum())} directed edges, density {G.sum()/ (36*35):.4f}, '
              f'mean out-degree {G.sum(axis=1).mean():.2f}')

    meta = dict(source='ST-MVL release, Yi et al. IJCAI 2016 (AQI-36)',
                stations=int(proc.shape[0]), steps=int(proc.shape[1]),
                missing_fraction=float(np.isnan(raw).mean()),
                graph_rule='symmetric k-nearest-neighbour on haversine distance',
                zip_sha256='d238fb6a605ef43f96b4428df62ad0ae1e330230f5b1cba62888af7bae3f1700')
    with open(os.path.join(OUT, 'aqi_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print('written ->', OUT)


if __name__ == '__main__':
    main()
