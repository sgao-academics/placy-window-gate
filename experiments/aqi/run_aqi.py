# -*- coding: utf-8 -*-
"""AQI-36 experiment (supplement S7).

Run inside the package:
    AQI_DATA=<data/aqi/built> AQI_RESULTS=<results> python run_aqi.py --workers 8
Directories default to the working project tree (03_data/real/built, 05_results)
so the same file runs in both places without editing.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, '02_code', 'placy', 'src'))
sys.path.insert(0, HERE)

DATA = os.environ.get('AQI_DATA', os.path.join(ROOT, '03_data', 'real', 'built'))
OUT = os.environ.get('AQI_RESULTS', os.path.join(ROOT, '05_results'))
CKPT_ROOT = os.path.join(OUT, 'e9_aqi2')
LOGS = os.environ.get('AQI_LOGS', os.path.join(ROOT, '_logs'))
for d in (OUT, CKPT_ROOT, LOGS):
    os.makedirs(d, exist_ok=True)

VARIANTS = ('std', 'log', 'diff', 'deseason',
            # missing-data axis, built by 03_data/real/build_missing_variants.py
            # 2 missing rates x 3 fill methods, plus a detrending cross-check and two
            # imputation-uncertainty / budget-sensitivity arms
            'm20interp', 'm20ffill', 'gffill', 'gmice', 'm20mice',
            'm20mice_i100', 'm20mice_r1', 'm20mice_r2', 'm20deseason')


def variant_dir(v, tag):
    d = os.path.join(CKPT_ROOT, v + tag)
    os.makedirs(os.path.join(d, 'mats'), exist_ok=True)
    return d


def window_task(job):
    """Compute both branches for one window; returns a JSON-serialisable dict."""
    idx, start, proc_path, vdir, LL, ml, wl, st = job
    import aqi_pvals as pvals

    proc = np.load(proc_path, mmap_mode='r')
    seg = np.asarray(proc[:, start:start + LL], dtype=float)
    if not np.isfinite(seg).all():
        return dict(idx=idx, start=start, error='non-finite segment')

    t0 = time.time()
    pv_g, n_g = pvals.granger_pvalues(seg, ml)
    tg = time.time() - t0
    t0 = time.time()
    pv_p, n_p = pvals.placy_pvalues(seg, ml, wl, st)
    tp = time.time() - t0

    np.save(os.path.join(vdir, 'mats', f'win{idx:02d}_granger.npy'), pv_g)
    np.save(os.path.join(vdir, 'mats', f'win{idx:02d}_placy.npy'), pv_p)

    n_pairs = pv_g.size - len(pv_g)
    return dict(idx=idx, start=start, secs_granger=tg, secs_placy=tp,
                tested_granger=n_g, tested_placy=n_p,
                det_granger=float((pv_g < 0.05).sum()) / n_pairs,
                det_placy=float((pv_p < 0.05).sum()) / n_pairs)


def write_progress(state):
    p = os.path.join(LOGS, 'aqi2_progress.json')
    with open(p + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    os.replace(p + '.tmp', p)


def run_variant(v, workers, LL, ml, wl, st, tag):
    proc_path = os.path.join(DATA, f'aqi_{v}.npy')
    proc = np.load(proc_path, mmap_mode='r')
    n, steps = proc.shape
    if not (1 < n <= 200 and steps > LL):
        print(f'ABORT {v}: expected (stations, time) with time > {LL}, got {proc.shape}', flush=True)
        return None
    n_win = steps // LL                     # full tiling, no overlap
    starts = [i * LL for i in range(n_win)]

    vdir = variant_dir(v, tag)
    jobs = [(i, s, proc_path, vdir, LL, ml, wl, st) for i, s in enumerate(starts)]

    done = {}
    for i in range(n_win):
        p = os.path.join(vdir, f'win{i:02d}.json')
        if os.path.exists(p):
            done[i] = json.load(open(p, encoding='utf-8'))
    if done:
        print(f'[{v}{tag}] resume: {len(done)} already done', flush=True)

    # gate on the first pending window so a broken setting never burns the grid
    for i, s, pp, vd, a, b, c, d in jobs:
        if i in done:
            continue
        rec = window_task((i, s, pp, vd, a, b, c, d))
        if rec.get('error'):
            print(f'ABORT {v}{tag}: {rec["error"]}', flush=True)
            return None
        if not rec['tested_placy'] or not rec['det_placy']:
            print(f'ABORT {v}{tag}: placy produced no testable pair on win{i}', flush=True)
            return None
        json.dump(rec, open(os.path.join(vdir, f'win{i:02d}.json'), 'w', encoding='utf-8'),
                  ensure_ascii=False)
        done[i] = rec
        print(f'[{v}{tag}] gate ok: win{i} {rec["secs_granger"]:.1f}s+{rec["secs_placy"]:.1f}s '
              f'det g={rec["det_granger"]:.3f} p={rec["det_placy"]:.3f}', flush=True)
        break

    pending = [j for j in jobs if j[0] not in done]
    if pending:
        import multiprocessing as mp
        ctx = mp.get_context('spawn')
        t0 = time.time()
        with ctx.Pool(processes=min(workers, len(pending))) as pool:
            for rec in pool.imap_unordered(window_task, pending):
                json.dump(rec, open(os.path.join(vdir, f'win{rec["idx"]:02d}.json'), 'w',
                                    encoding='utf-8'), ensure_ascii=False)
                done[rec['idx']] = rec
                el = time.time() - t0
                print(f'[{v}{tag} {len(done)}/{n_win}] win{rec["idx"]} '
                      f'det g={rec["det_granger"]:.3f} p={rec["det_placy"]:.3f} ({el:.0f}s)',
                      flush=True)
                write_progress(dict(variant=v + tag, done=sorted(done), total=n_win,
                                    elapsed_sec=round(el, 1)))

    rows = [done[i] for i in sorted(done)]
    summary = dict(variant=v, tag=tag, n=n, steps=steps, windows=len(rows), starts=starts,
                   protocol=dict(L=LL, max_lags=ml, window_length=wl, stride=st),
                   per_window=rows)
    json.dump(summary, open(os.path.join(vdir, 'summary.json'), 'w', encoding='utf-8'),
              indent=2, ensure_ascii=False)
    print(f'[{v}{tag}] done: {len(rows)} windows', flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--variants', default=','.join(VARIANTS))
    ap.add_argument('--L', type=int, default=500, help='segment length in steps')
    ap.add_argument('--maxlags', type=int, default=10, help='VAR lag order')
    ap.add_argument('--window', type=int, default=50, help='spectral window length')
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--tag', default='', help='suffix for the output directory')
    args = ap.parse_args()

    tag = args.tag
    if not tag and (args.L != 500 or args.maxlags != 10):
        tag = f'_L{args.L}_m{args.maxlags}'
    vs = [x.strip() for x in args.variants.split(',') if x.strip()]
    for v in vs:
        assert v in VARIANTS, v

    print(f'protocol L={args.L} max_lags={args.maxlags} window={args.window} '
          f'stride={args.stride} tag={tag!r}', flush=True)
    for v in vs:
        print(f'\n===== variant {v}{tag} =====', flush=True)
        run_variant(v, args.workers, args.L, args.maxlags, args.window, args.stride, tag)
    write_progress(dict(done='all', variant='all', phase='finished'))
    print('\nall done -> 05_results/e9_aqi2/', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
