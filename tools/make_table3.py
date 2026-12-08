"""Regenerate the per-cell gate table (Table III of the paper) as LaTeX rows.

Every value comes from the records: the two detection rates and the decision from
e4_selector_eval.json, the two mean F1 values from the per-seed rows in
e4_selector.json.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import paths  # noqa: E402

RES = paths.RESULTS

with open(os.path.join(RES, "e4_selector_eval.json"), encoding="utf-8") as f:
    ev = json.load(f)

rows = []
for p in ev["picks"]:
    C, sb = round(p["C"], 2), round(p["sb"], 1)
    ft = float(np.mean(p["f_raw"]))
    fs = float(np.mean(p["f_p"]))
    best = "S" if fs > ft else "T"
    chosen = "S" if p["use_s"] else "T"
    rows.append((C, sb, p["det_t"], p["det_s"], chosen, ft, fs, chosen == best))

lines = []
for C, sb, dt, ds, ch, ft, fs, ok in rows:
    lines.append("%.2f & %.0f & %.3f & %.3f & %s & %.3f & %.3f & %s \\\\"
                 % (C, sb, dt, ds, ch, ft, fs,
                    "$\\checkmark$" if ok else "$\\times$"))

print("\n".join(lines))
print("\ncorrect: %d / %d" % (sum(1 for r in rows if r[7]), len(rows)))
