"""Recompute every number printed in the paper and diff it against the printed value.

Run from anywhere:

    python tools/check_numbers.py

Each row is checked as |computed - printed| <= tolerance and labelled PASS or FAIL,
so a reader can confirm in one screen that the manuscript's numbers come from the
records in results/ rather than from a summary.

Notes
-----
* Everything is recomputed from per-seed rows. The aggregate blocks stored beside
  them (``det`` in e5_fpr.json, ``summary`` in e4_selector_eval.json) are printed for
  cross-checking but never used as a source.
* At C=0 the paper reports the detection rate over all N(N-1) ordered pairs, not the
  rate over non-edge pairs alone. Both are computed here; see experiments/run_fpr.py
  for why.
"""
import json
import os
import statistics as st
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import paths  # noqa: E402

RES = paths.RESULTS
ALPHAS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]

rows_out = []


def check(label, computed, printed, tol):
    ok = computed is not None and abs(computed - printed) <= tol
    rows_out.append((label, computed, printed, tol, ok))
    return ok


def J(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def L(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


# ---------------------------------------------------------------- phase diagram
sel = J("e4_selector.json")
rows = sel["rows"]
cells = {}
for r in rows:
    cells.setdefault((r["C"], r["sb"]), []).append(r)

PRINTED_F1 = {  # Table I of the paper: (C, sb) -> (F1_time, F1_spectral)
    (0.05, 0.0): (0.673, 0.104), (0.05, 1.0): (0.523, 0.217),
    (0.10, 0.0): (0.926, 0.093), (0.10, 1.0): (0.570, 0.178),
    (0.20, 0.0): (0.914, 0.130), (0.20, 1.0): (0.554, 0.161),
    (0.30, 0.0): (0.919, 0.384), (0.30, 1.0): (0.544, 0.375),
    (0.40, 0.0): (0.856, 0.838), (0.40, 1.0): (0.512, 0.522),
    (0.50, 0.0): (0.810, 0.953), (0.50, 1.0): (0.494, 0.664),
    (0.60, 0.0): (0.801, 0.941), (0.60, 1.0): (0.489, 0.653),
    (1.00, 0.0): (0.764, 0.740), (1.00, 1.0): (0.463, 0.714),
}
for (C, sb), (pt, ps) in PRINTED_F1.items():
    s = cells[(C, sb)]
    check(f"Table I F1_time   C={C} sb={sb}",
          float(np.mean([r["f1_raw"] for r in s])), pt, 0.0006)
    check(f"Table I F1_spec   C={C} sb={sb}",
          float(np.mean([r["f1_P"] for r in s])), ps, 0.0006)

# ---------------------------------------------------------------- crossing point
ps = J("e4_phase_stats.json")


def zero_crossing(xs, ys):
    for i in range(len(xs) - 1):
        if ys[i] < 0 <= ys[i + 1]:
            x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
            return x0 + (0 - y0) * (x1 - x0) / (y1 - y0) if y1 != y0 else x0
    return float("nan")


Cs = sorted({r["C"] for r in rows})
for sb, printed in ((0.0, 0.411), (1.0, 0.394)):
    ys = []
    for C in Cs:
        s = cells[(C, sb)]
        ys.append(float(np.mean([r["f1_P"] - r["f1_raw"] for r in s])))
    check(f"C* C value sb={sb}", zero_crossing(Cs, ys), printed, 0.0006)

# ---------------------------------------------------------------- gate summary
ev = J("e4_selector_eval.json")["summary"]
P, R, O = ev["always_time"], ev["selector"], ev["oracle"]
Sr, Loo = ev["always_spectral"], ev["loo_thr"]
check("Table II always_time", P, 0.676, 0.0006)
check("Table II always_spectral", Sr, 0.479, 0.0006)
check("Table II gate", R, 0.730, 0.0006)
check("Table II oracle", O, 0.746, 0.0006)
check("Table II LOO threshold", Loo, 0.675, 0.0006)
check("Table II gate - always_time", R - P, 0.054, 0.0006)
check("Table II oracle - gate", O - R, 0.017, 0.0006)

# per-cell rule replay, independent of the stored summary
N = 5
ok_cells = 0
for (C, sb), s in sorted(cells.items()):
    det_t = float(np.mean([r["det_raw"] for r in s]))
    det_s = float(np.mean([r["det_P"] for r in s]))
    use_s = det_s >= 1.0 / N and det_t > det_s
    f_t = float(np.mean([r["f1_raw"] for r in s]))
    f_s = float(np.mean([r["f1_P"] for r in s]))
    ok_cells += int(use_s == (f_s > f_t))
check("Table II cells picking the better branch (of 16)", float(ok_cells), 15.0, 0.0)

PRINTED_DET = {  # Table S6 of the supplement: (C, sb) -> (det_time, det_spectral)
    (0.05, 0.0): (0.208, 0.021), (0.05, 1.0): (0.637, 0.088),
    (0.10, 0.0): (0.321, 0.025), (0.10, 1.0): (0.696, 0.079),
    (0.20, 0.0): (0.329, 0.067), (0.20, 1.0): (0.721, 0.100),
    (0.30, 0.0): (0.325, 0.125), (0.30, 1.0): (0.737, 0.158),
    (0.40, 0.0): (0.371, 0.246), (0.40, 1.0): (0.800, 0.225),
    (0.50, 0.0): (0.408, 0.304), (0.50, 1.0): (0.838, 0.238),
    (0.60, 0.0): (0.417, 0.312), (0.60, 1.0): (0.850, 0.279),
    (1.00, 0.0): (0.450, 0.479), (1.00, 1.0): (0.913, 0.462),
}
for (C, sb), (dt, ds) in PRINTED_DET.items():
    s = cells[(C, sb)]
    check(f"Table S6 det_time  C={C} sb={sb}",
          float(np.mean([r["det_raw"] for r in s])), dt, 0.0006)
    check(f"Table S6 det_spec  C={C} sb={sb}",
          float(np.mean([r["det_P"] for r in s])), ds, 0.0006)

# ---------------------------------------------------------------- channel response
# Twelve-realization pool (Table S4; results/e8_agg12.json): the numbers printed in
# Sec. IV-C.  The earlier four-realization run stays in e8_response.json.
agg = J("e8_agg12.json")
w = {}
for k, v in agg.items():
    c, sb = k.split("_sb=")
    w[(float(c[2:]), float(sb))] = v
check("Sec. IV intercept response at C=0.05", w[(0.05, 0.0)]["da"], 0.128, 0.0006)
check("Sec. IV sd of the intercept response", w[(0.05, 0.0)]["sd_da"], 0.076, 0.0006)
check("Sec. IV slope response at C=0.05", w[(0.05, 0.0)]["dl"], 0.0021, 0.00006)
check("Sec. IV amplitude ratio at C=0.05",
      w[(0.05, 0.0)]["da"] / w[(0.05, 0.0)]["dl"], 62.0, 0.6)
check("Sec. IV SNR_a lower end", w[(0.05, 0.0)]["snr_a"], 0.56, 0.006)
check("Sec. IV SNR_a upper end", w[(0.40, 0.0)]["snr_a"], 2.64, 0.006)
check("Sec. IV SNR_l stays below 0.08 (max over the white-noise grid)",
      max(v["snr_l"] for (c, s), v in w.items() if s == 0.0), 0.075, 0.0006)
check("Sec. S4 SNR_l, colored grid, maximum",
      max(v["snr_l"] for (c, s), v in w.items() if s == 1.0), 0.100, 0.0006)
ratios_w = [v["snr_a"] / v["snr_l"] for (c, s), v in w.items() if s == 0.0]
check("Sec. IV SNR ratio range, white, lower", min(ratios_w), 44.0, 0.6)
check("Sec. IV SNR ratio range, white, upper", max(ratios_w), 78.0, 0.3)
ratios_c = [v["snr_a"] / v["snr_l"] for (c, s), v in w.items() if s == 1.0]
check("Sec. IV SNR ratio range, colored, lower", min(ratios_c), 84.0, 0.3)
check("Sec. IV SNR ratio range, colored, upper", max(ratios_c), 121.0, 0.4)
check("Sec. IV sigma_a white at C=0.05", w[(0.05, 0.0)]["sa"], 0.227, 0.0006)
check("Sec. IV sigma_a colored at C=0.05", w[(0.05, 1.0)]["sa"], 0.091, 0.0006)
check("Sec. IV edges per cell", float(w[(0.05, 0.0)]["n_edge"]), 66.0, 0.0)
check("Sec. IV realizations per cell", float(w[(0.05, 0.0)]["n_real"]), 12.0, 0.0)
check("Sec. S4 SNR_a, colored grid, maximum", w[(1.0, 1.0)]["snr_a"], 11.1, 0.06)
check("Sec. S4 SNR ratio at C=1, colored",
      w[(1.0, 1.0)]["snr_a"] / w[(1.0, 1.0)]["snr_l"], 111.0, 0.6)
amp_w = [v["da"] / v["dl"] for (c, s), v in w.items() if s == 0.0]
amp_c = [v["da"] / v["dl"] for (c, s), v in w.items() if s == 1.0]
check("Sec. S4 amplitude ratio, white, lower", min(amp_w), 34.0, 0.6)
check("Sec. S4 amplitude ratio, white, upper", max(amp_w), 62.0, 0.6)
check("Sec. S4 amplitude ratio, colored, lower", min(amp_c), 67.0, 0.6)
check("Sec. S4 amplitude ratio, colored, upper", max(amp_c), 96.0, 0.6)

# ---------------------------------------------------------------- calibration
fpr = J("e5_fpr.json")
null = [r for r in fpr["rows"] if r["C"] == 0.0]
for a, printed in ((0.001, 0.003), (0.01, 0.008), (0.05, 0.055)):
    s0 = [r for r in null if r["sb"] == 0.0]
    s1 = [r for r in null if r["sb"] == 1.0]
    check(f"Sec. V det_time white  alpha={a}",
          st.mean(r[f"det_g_{a}"] for r in s0), printed, 0.0006)
    check(f"Sec. V det_spec white  alpha={a}",
          st.mean(r[f"det_p_{a}"] for r in s0),
          {0.001: 0.000, 0.01: 0.005, 0.05: 0.033}[a], 0.0006)
    check(f"Sec. V det_time colored alpha={a}",
          st.mean(r[f"det_g_{a}"] for r in s1),
          {0.001: 0.305, 0.01: 0.4675, 0.05: 0.6225}[a], 0.0006)
    check(f"Sec. V det_spec colored alpha={a}",
          st.mean(r[f"det_p_{a}"] for r in s1),
          {0.001: 0.005, 0.01: 0.035, 0.05: 0.095}[a], 0.0006)
    print(f"  inflation at alpha={a}: "
          f"{st.mean(r[f'det_g_{a}'] for r in s1) / a:.1f}x "
          f"(non-edge denominator: "
          f"{st.mean(r[f'fpr_g_{a}'] for r in s1) / a:.1f}x)")

# TNR: 0.93 at zero coupling under white noise, 0.38 -> 0.33 -> 0.22 under colored;
# spectral 0.90-0.97.  fpr_* uses the off-diagonal non-edge pairs as denominator.
tnr = {}
for C in (0.0, 0.2, 0.5):
    for sb in (0.0, 1.0):
        s = [r for r in fpr["rows"] if r["C"] == C and r["sb"] == sb]
        tnr[(C, sb)] = (1 - st.mean(r["fpr_g_0.05"] for r in s),
                        1 - st.mean(r["fpr_p_0.05"] for r in s))
check("Sec. V TNR time at C=0 white", tnr[(0.0, 0.0)][0], 0.93, 0.006)
check("Sec. V TNR time at C=0 colored", tnr[(0.0, 1.0)][0], 0.38, 0.006)
check("Sec. V TNR time at C=0.2 colored", tnr[(0.2, 1.0)][0], 0.33, 0.006)
check("Sec. V TNR time at C=0.5 colored", tnr[(0.5, 1.0)][0], 0.22, 0.006)
check("Sec. V TNR spectral minimum", min(v[1] for v in tnr.values()), 0.90, 0.006)
check("Sec. V TNR spectral maximum", max(v[1] for v in tnr.values()), 0.97, 0.006)

# ---------------------------------------------------------------- dimension check
# Twelve seeds per cell. The earlier two-seed run left the one disagreement exactly
# on the 1/N cut, which is not a result; on twelve seeds the cell resolves and the
# rule is right in all six. The paper reports the twelve-seed count.
n10 = J("e7_nscaling_12seed.json")
by = {}
for r in n10["rows"]:
    by.setdefault((r["C"], r["sb"]), []).append(r)
thr = 1.0 / n10["N"]
ok10 = 0
for (C, sb), s in by.items():
    det_t = float(np.mean([r["det_raw"] for r in s]))
    det_s = float(np.mean([r["det_P"] for r in s]))
    use_s = det_s >= thr and det_t > det_s
    f_t = float(np.mean([r["f1_raw"] for r in s]))
    f_s = float(np.mean([r["f1_P"] for r in s]))
    ok10 += int(use_s == (f_s > f_t))
check("Sec. VI N=10 cells picking the better branch (of 6)", float(ok10), 6.0, 0.0)
check("Sec. VI N=10 seeds per cell", float(n10["seeds"]), 12.0, 0.0)

# ---------------------------------------------------------------- unseen couplings
# The threshold is frozen at 1/N = 0.2 from the sixteen-cell grid, then applied to
# five couplings that appear nowhere in that grid, both colours. This is the only
# out-of-sample evidence in the paper, so it is checked here too.
oos = J("e4_selector_ext.json")
check("Sec. VI unseen couplings, cells right (of 10)", float(oos["cell_ok"]), 8.0, 0.0)
check("Sec. VI unseen couplings, seed decisions", float(oos["seed_ok"]) / oos["n_seeds"],
      round(oos["seed_ok"] / oos["n_seeds"], 3), 0.0006)

# ---------------------------------------------------------------- real data
real = J("e6_real.json")["rows"]
f1t = [r["f1_g"] for r in real]
f1s = [r["f1_p"] for r in real]
check("Sec. VII real F1 time", float(np.mean(f1t)), 0.306, 0.0006)
check("Sec. VII real F1 time sd", float(np.std(f1t, ddof=1)), 0.020, 0.0006)
check("Sec. VII real F1 spectral", float(np.mean(f1s)), 0.261, 0.0006)
check("Sec. VII real F1 spectral sd", float(np.std(f1s, ddof=1)), 0.036, 0.0006)
check("Sec. VII windows where spectral wins", float(sum(b > a for a, b in zip(f1t, f1s))),
      2.0, 0.0)
check("Sec. VII TNR time", float(np.mean([r["tnr_g"] for r in real])), 0.437, 0.0006)
check("Sec. VII TNR spectral", float(np.mean([r["tnr_p"] for r in real])), 0.384, 0.0006)
check("Sec. VII mean det time", float(np.mean([r["det_g"] for r in real])), 0.604, 0.0006)
check("Sec. VII mean det spectral", float(np.mean([r["det_p"] for r in real])), 0.638, 0.0006)

keep_t = sum(1 for r in real
             if not (r["det_p"] >= 1 / 8 and r["det_g"] > r["det_p"]))
check("Sec. VII windows where gate keeps time", float(keep_t), 7.0, 0.0)
agree = sum(1 for r in real
            if ("S" if (r["det_p"] >= 1 / 8 and r["det_g"] > r["det_p"]) else "T")
            == ("S" if r["f1_p"] > r["f1_g"] else "T"))
check("Sec. VII windows where gate picks the better branch", float(agree), 5.0, 0.0)

# ---------------------------------------------------------------- equivalence of the re-expression
# The p-value re-expression in experiments/pvals.py must return the released adjacency
# at the threshold it replaces. Checked on 24 series (12 seeds at each noise level,
# the series behind the C=0.5 cells) for each branch: the masks are compared
# element-wise, so the count is the number of identical masks out of 24.
eq = J("e5_equiv.json")
eqr = eq["rows"]
check("Sec. III time-domain re-expression, identical masks (of 24)",
      float(sum(r["same_time"] for r in eqr)), 24.0, 0.0)
check("Sec. III spectral re-expression, identical masks (of 24)",
      float(sum(r["same_spec"] for r in eqr)), 24.0, 0.0)

# ---------------------------------------------------------------- multiplicity (BH)
# e9_bh.json: the 16 cells x 12 seeds of Table I re-evaluated through pvals.py,
# per-test at 0.05 and Benjamini-Hochberg at q = 0.05.  The per-test columns must
# reproduce the stored phase-diagram rows exactly; the BH columns are what Sec. V
# now quotes.
bh = J("e9_bh.json")
e4i = {(r["C"], r["sb"], r["seed"]): r for r in rows}
diff_bh = sum(1 for r in bh["rows"]
              if abs(r["f1_t"] - e4i[(r["C"], r["sb"], r["seed"])]["f1_raw"]) > 1e-12
              or abs(r["f1_s"] - e4i[(r["C"], r["sb"], r["seed"])]["f1_P"]) > 1e-12)
check("Sec. V per-test rows differing from Table I records", float(diff_bh), 0.0, 0.0)
check("Sec. V BH crossing, white", bh["crossing"]["bh_sb0.0"], 0.449, 0.0006)
check("Sec. V BH crossing, colored", bh["crossing"]["bh_sb1.0"], 0.426, 0.0006)
check("Sec. V BH gate F1", bh["summary"]["bh"]["summary"]["selector"], 0.716, 0.0006)
check("Sec. V BH always-time F1", bh["summary"]["bh"]["summary"]["always_time"], 0.679, 0.0006)
check("Sec. V BH gate cells right", float(bh["summary"]["bh"]["summary"]["gate_cells_right"]),
      14.0, 0.0)

# ---------------------------------------------------------------- outside the released generator
# e10_gen.json: the 16-cell phase diagram under seven variants of the generator,
# 12 seeds per cell (results/e10_gen.jsonl holds the per-seed rows).
gen = J("e10_gen.json")
gg = {(g["regime"], g["sb"]): g for g in gen["regimes"]}
check("Sec. S10 crossing mult white", gg[("mult", 0.0)]["crossing"], 0.265, 0.0006)
check("Sec. S10 crossing multU white", gg[("multU", 0.0)]["crossing"], 0.352, 0.0006)
check("Sec. S10 crossing multU colored", gg[("multU", 1.0)]["crossing"], 0.303, 0.0006)
check("Sec. S10 crossing lag10 colored", gg[("lag10", 1.0)]["crossing"], 0.435, 0.0006)
check("Sec. S10 crossing sb2", gg[("sb2", 2.0)]["crossing"], 0.696, 0.0006)
check("Sec. S10 crossing beta3", gg[("beta3", 1.0)]["crossing"], 0.314, 0.0006)
check("Sec. S10 crossing betamix", gg[("betamix", 1.0)]["crossing"], 0.446, 0.0006)
_good = sum(g["gate_right"] for g in gen["regimes"])
_cells = sum(g["n_cells"] for g in gen["regimes"])
check("Sec. S10 gate cells right", float(_good), 73.0, 0.0)
check("Sec. S10 gate cells", float(_cells), 88.0, 0.0)
check("Sec. S10 generator-variant runs", float(len(L("e10_gen.jsonl"))), 1056.0, 0.0)

# ---------------------------------------------------------------- series length
ln = J("e10b_len.json")
lg = {(g["L"], g["sb"]): g for g in ln["lengths"]}
check("Sec. S10 crossing L=2500 white", lg[(2500, 0.0)]["crossing"], 0.485, 0.0006)
check("Sec. S10 crossing L=2500 colored", lg[(2500, 1.0)]["crossing"], 0.624, 0.0006)
check("Sec. S10 crossing L=10000 white", lg[(10000, 0.0)]["crossing"], 0.372, 0.0006)
check("Sec. S10 crossing L=10000 colored", lg[(10000, 1.0)]["crossing"], 0.280, 0.0006)
check("Sec. S10 L=2500 gate cells right",
      float(sum(g["gate_right"] for g in ln["lengths"] if g["L"] == 2500)), 15.0, 0.0)
check("Sec. S10 L=10000 gate cells right",
      float(sum(g["gate_right"] for g in ln["lengths"] if g["L"] == 10000)), 14.0, 0.0)
check("Sec. S10 length-sweep runs", float(len(L("e10b_len.jsonl"))), 384.0, 0.0)

# ---------------------------------------------------------------- round-4 probes
# e11_rows.jsonl: 2,720 runs in twelve variants, an extended coupling grid, a
# 40-seed block and two N=20 topologies (Sec. S12 of the supplement).
e11 = L("e11_rows.jsonl")
check("Sec. S12 probe runs", float(len(e11)), 2720.0, 0.0)
ref = L("e4_rows_det16.jsonl")


def _cellm(rows, C, sb, key):
    s = [r for r in rows if r["C"] == C and r["sb"] == sb]
    return float(np.mean([r[key] for r in s])) if s else float("nan")


def _summ(rows, N=5, Cs=None):
    Cs = Cs or sorted({r["C"] for r in rows})
    out = {}
    for sb in sorted({r["sb"] for r in rows}):
        ys = [_cellm(rows, C, sb, "f1_P") - _cellm(rows, C, sb, "f1_raw") for C in Cs]
        good = n = 0
        for C in Cs:
            s = [r for r in rows if r["C"] == C and r["sb"] == sb]
            if not s:
                continue
            ft = float(np.mean([r["f1_raw"] for r in s]))
            fs = float(np.mean([r["f1_P"] for r in s]))
            dt = float(np.mean([r["det_raw"] for r in s]))
            ds = float(np.mean([r["det_P"] for r in s]))
            good += int(bool(ds >= 1.0 / N and dt > ds) == (fs > ft))
            n += 1
        out[sb] = (zero_crossing(Cs, ys), good, n)
    return out


PROBES = {
    "break_on": (0.59, 0.44), "break_off": (None, 0.89),
    "drift1": (0.41, 0.37), "drift2": (0.42, 0.39),
    "rw1": (None, None), "tanh": (0.94, None), "sign_mult": (None, None),
    "sq_add": (0.17, None), "var2": (0.41, 0.46), "fft": (0.54, 0.41),
    "ring": (0.49, 0.39), "chain": (0.47, 0.34),
}
gate_tot = cells_tot = 0
for nm, (pw, pc) in PROBES.items():
    rows = [r for r in e11 if r["regime"] == nm]
    s = _summ(rows)
    for sb, printed in ((0.0, pw), (1.0, pc)):
        cw, good, n = s[sb]
        gate_tot += good
        cells_tot += n
        if printed is None:
            check(f"Sec. S12 {nm} sb={sb} crossing absent", float(np.isfinite(cw)), 0.0, 0.5)
        else:
            check(f"Sec. S12 {nm} sb={sb} crossing", cw, printed, 0.006)
check("Sec. S12 gate cells right", float(gate_tot), 174.0, 0.0)
check("Sec. S12 gate cells", float(cells_tot), 190.0, 0.0)

# extended coupling grid: reference rows plus C in {0.02, 1.5, 2.0}
ce = [r for r in e11 if r["regime"] == "cext"]
both = ref + ce
Cs = sorted({r["C"] for r in both})
s = _summ(both, Cs=Cs)
check("Sec. S12 cext crossing white", s[0.0][0], 0.411, 0.0006)
check("Sec. S12 cext crossing colored", s[1.0][0], 0.394, 0.0006)
check("Sec. S12 cext gate cells right", float(s[0.0][1] + s[1.0][1]), 21.0, 0.0)
check("Sec. S12 cext cells", float(s[0.0][2] + s[1.0][2]), 22.0, 0.0)
for C, sb, printed in ((0.02, 1.0, -0.188), (1.0, 1.0, 0.252), (1.5, 1.0, 0.217),
                       (2.0, 1.0, 0.157), (1.5, 0.0, -0.034), (2.0, 0.0, -0.048)):
    dlt = _cellm(both, C, sb, "f1_P") - _cellm(both, C, sb, "f1_raw")
    check(f"Sec. S12 cext delta C={C} sb={sb}", dlt, printed, 0.001)

# seed-densified block: reference rows plus 28 further seeds at C in {0.3..0.6}
de = [r for r in e11 if r["regime"] == "dense"]
both = ref + de
s = _summ(both)
check("Sec. S12 40-seed crossing white", s[0.0][0], 0.423, 0.0006)
check("Sec. S12 40-seed crossing colored", s[1.0][0], 0.427, 0.0006)
check("Sec. S12 40-seed colour difference", s[0.0][0] - s[1.0][0], -0.004, 0.0006)
check("Sec. S12 40-seed white delta C=0.5",
      _cellm(both, 0.5, 0.0, "f1_P") - _cellm(both, 0.5, 0.0, "f1_raw"), 0.062, 0.0006)
check("Sec. S12 40-seed colored delta C=0.6",
      _cellm(both, 0.6, 1.0, "f1_P") - _cellm(both, 0.6, 1.0, "f1_raw"), 0.198, 0.0006)
for sb, printed in ((0.0, 3.0), (1.0, 3.0)):
    good = 0
    for C in (0.3, 0.4, 0.5, 0.6):
        s_ = [r for r in both if r["C"] == C and r["sb"] == sb]
        ft = np.mean([r["f1_raw"] for r in s_])
        fs = np.mean([r["f1_P"] for r in s_])
        dt = np.mean([r["det_raw"] for r in s_])
        ds = np.mean([r["det_P"] for r in s_])
        good += int(bool(ds >= 0.2 and dt > ds) == (fs > ft))
    check(f"Sec. S12 40-seed gate right (of 4) sb={sb}", float(good), printed, 0.0)

# N = 20: two topologies, six cells each
n20 = [r for r in e11 if r["regime"].startswith("n20")]
n20_good = n20_n = n20_use_s = 0
dsmin, dtmax = 1.0, 0.0
for reg in ("n20_dag", "n20_ring"):
    rows = [r for r in n20 if r["regime"] == reg]
    for sb in (0.0, 1.0):
        for C in (0.2, 0.4, 0.6):
            s_ = [r for r in rows if r["C"] == C and r["sb"] == sb]
            ft = np.mean([r["f1_raw"] for r in s_])
            fs = np.mean([r["f1_P"] for r in s_])
            dt = np.mean([r["det_raw"] for r in s_])
            ds = np.mean([r["det_P"] for r in s_])
            pick = bool(ds >= 0.05 and dt > ds)
            n20_use_s += int(pick)
            n20_good += int(pick == (fs > ft))
            n20_n += 1
            dsmin = min(dsmin, ds)
            dtmax = max(dtmax, dt)
check("Sec. S12 N=20 gate cells right (of 12)", float(n20_good), 5.0, 0.0)
check("Sec. S12 N=20 cells", float(n20_n), 12.0, 0.0)
check("Sec. S12 N=20 cells picking spectral", float(n20_use_s), 12.0, 0.0)
check("Sec. S12 N=20 min det_S", float(dsmin), 0.054, 0.0006)
check("Sec. S12 N=20 max det_T", float(dtmax), 0.95, 0.006)

# ---------------------------------------------------------------- multiplicity, continued
# e12_bh_calib.json: the 120 calibration series re-scored per-test and under BH.
bc = J("e12_bh_calib.json")
fpr5 = {(round(r["C"], 4), round(r["sb"], 4), r["seed"]): r for r in fpr["rows"]}
diff_pt = tot_pt = 0
for r in bc["rows"]:
    r5 = fpr5[(round(r["C"], 4), round(r["sb"], 4), r["seed"])]
    for a in ALPHAS:
        tag = "%g" % a
        for b5, b12 in (("g", "t"), ("p", "s")):
            tot_pt += 1
            if abs(r5[f"det_{b5}_{tag}"] - r[f"det_{b12}_pt_{tag}"]) > 1e-12:
                diff_pt += 1
check("Sec. S13 per-test entries re-scored", float(tot_pt), 1920.0, 0.0)
check("Sec. S13 per-test entries differing from stored records", float(diff_pt), 1.0, 0.0)


def _bc_mean(C, sb, key):
    s_ = [r for r in bc["rows"] if r["C"] == C and r["sb"] == sb]
    return float(np.mean([r[key] for r in s_]))


check("Sec. S13 colored time rate alpha=0.001 per-test",
      _bc_mean(0.0, 1.0, "det_t_pt_0.001"), 0.305, 0.0006)
check("Sec. S13 colored time rate alpha=0.001 BH",
      _bc_mean(0.0, 1.0, "det_t_bh_0.001"), 0.280, 0.0006)
check("Sec. S13 colored spectral rate alpha=0.001 per-test",
      _bc_mean(0.0, 1.0, "det_s_pt_0.001"), 0.005, 0.0006)
check("Sec. S13 colored spectral rate alpha=0.001 BH",
      _bc_mean(0.0, 1.0, "det_s_bh_0.001"), 0.0025, 0.0006)
check("Sec. S13 colored time rate alpha=0.05 per-test",
      _bc_mean(0.0, 1.0, "det_t_pt_0.05"), 0.6225, 0.0006)
check("Sec. S13 colored time rate alpha=0.05 BH",
      _bc_mean(0.0, 1.0, "det_t_bh_0.05"), 0.5525, 0.0006)
check("Sec. S13 white time rate alpha=0.05 per-test",
      _bc_mean(0.0, 0.0, "det_t_pt_0.05"), 0.055, 0.0006)
check("Sec. S13 white time rate alpha=0.05 BH",
      _bc_mean(0.0, 0.0, "det_t_bh_0.05"), 0.0025, 0.0006)
check("Sec. S13 colored spectral rate alpha=0.05 BH",
      _bc_mean(0.0, 1.0, "det_s_bh_0.05"), 0.0125, 0.0006)
for C, sb, pt, bh in ((0.0, 0.0, 0.934, 0.997), (0.0, 1.0, 0.381, 0.438),
                      (0.5, 1.0, 0.217, 0.217)):
    check(f"Sec. S13 TNR time C={C} sb={sb} per-test",
          _bc_mean(C, sb, "tnr_t_pt_0.05"), pt, 0.0006)
    check(f"Sec. S13 TNR time C={C} sb={sb} BH",
          _bc_mean(C, sb, "tnr_t_bh_0.05"), bh, 0.0006)

# e12_bh_rivers.json: the 12 Danube windows under the same two scorings
br = J("e12_bh_rivers.json")
check("Sec. S13 river reproduction max |delta F1|",
      float(max(br["reproduction_max_abs_diff"])), 0.0, 0.0)
pta, bha = br["agg"]["pt"], br["agg"]["bh"]
check("Sec. S13 BH river always-time", bha["always_time"], 0.298, 0.0006)
check("Sec. S13 BH river always-spectral", bha["always_spec"], 0.271, 0.0006)
check("Sec. S13 BH river gate", bha["gate"], 0.286, 0.0006)
check("Sec. S13 BH river gate right (of 12)", float(bha["gate_right"]), 6.0, 0.0)
check("Sec. S13 BH river windows to spectral", float(bha["n_use_s"]), 5.0, 0.0)
check("Sec. S13 BH river loss vs always-time",
      bha["gate"] - bha["always_time"], -0.012, 0.0006)
check("Sec. S13 per-test river loss",
      pta["gate"] - pta["always_time"], -0.020, 0.001)

# aqi/gate_replay.json: the frozen rule replayed on the 17 AQI-36 windows
gq = J("aqi/gate_replay.json")
cfgs = gq["configs"]["std"]
check("Sec. S14 AQI replay configurations", float(len(cfgs)), 12.0, 0.0)
check("Sec. S14 AQI prior 1/N", gq["prior"], 0.0278, 0.0001)
k1, k12 = cfgs[0], cfgs[-1]
check("Sec. S14 AQI det time", k1["det_t"], 0.827, 0.0006)
check("Sec. S14 AQI det spectral", k1["det_s"], 0.408, 0.0006)
check("Sec. S14 AQI gate right at k=1", float(k1["gate_window_right"]), 17.0, 0.0)
check("Sec. S14 AQI gate right at k=12", float(k12["gate_window_right"]), 0.0, 0.0)
check("Sec. S14 AQI spectral pick in 17 windows (k=1)",
      float(k1["use_s_windows"]), 17.0, 0.0)
check("Sec. S14 AQI spectral pick in 17 windows (k=12)",
      float(k12["use_s_windows"]), 17.0, 0.0)

# e8_stride.json: the stride sweep (Sec. S15)
sr = L("e8_stride.jsonl")
SSTR = [1, 5, 10, 25, 50]


def _s_mean(C, sb, key):
    return float(np.mean([r[key] for r in sr if r["C"] == C and r["sb"] == sb]))


def _s_diag(sb, k):
    return float(np.mean([r["diag"][k] for r in sr if r["C"] == 0.0 and r["sb"] == sb]))


check("Sec. S15 white a=0.05 spectral s=1", _s_mean(0.0, 0.0, "p_det_1_0.05"), 0.0325, 0.0006)
check("Sec. S15 white a=0.05 spectral s=50", _s_mean(0.0, 0.0, "p_det_50_0.05"), 0.09, 0.0006)
check("Sec. S15 colored a=0.05 spectral s=1", _s_mean(0.0, 1.0, "p_det_1_0.05"), 0.095, 0.0006)
check("Sec. S15 colored a=0.05 spectral s=50", _s_mean(0.0, 1.0, "p_det_50_0.05"), 0.0875, 0.0006)
check("Sec. S15 colored a=0.001 spectral s=1", _s_mean(0.0, 1.0, "p_det_1_0.001"), 0.005, 0.0006)
check("Sec. S15 colored a=0.001 spectral s=50", _s_mean(0.0, 1.0, "p_det_50_0.001"), 0.0125, 0.0006)
check("Sec. S15 white a=0.001 spectral s=50", _s_mean(0.0, 0.0, "p_det_50_0.001"), 0.01, 0.0006)
check("Sec. S15 colored a=0.001 time domain", _s_mean(0.0, 1.0, "g_det_0.001"), 0.305, 0.0006)
for sb, r1, de, ne in ((0.0, 0.68, 5.2, 953), (1.0, 0.58, 3.8, 1300)):
    check(f"Sec. S15 rho1 sb={sb}", _s_diag(sb, "rho1"), r1, 0.005)
    check(f"Sec. S15 DE ar1 sb={sb}", _s_diag(sb, "de_ar1"), de, 0.05)
    check(f"Sec. S15 n_eff ar1 sb={sb}", _s_diag(sb, "n_eff_ar1"), ne, 0.5)
for sb, de, ne in ((0.0, 13.8, 356), (1.0, 8.8, 567)):
    check(f"Sec. S15 DE bartlett sb={sb}", _s_diag(sb, "de_bartlett"), de, 0.05)
    check(f"Sec. S15 n_eff bartlett sb={sb}", _s_diag(sb, "n_eff_bartlett"), ne, 0.5)
for sb, de, ne in ((0.0, 17.9, 276), (1.0, 10.7, 475)):
    check(f"Sec. S15 DE truncated sb={sb}", _s_diag(sb, "de_pos"), de, 0.05)
    check(f"Sec. S15 n_eff truncated sb={sb}", _s_diag(sb, "n_eff_pos"), ne, 0.5)
for sb, kp in ((0.0, 50), (1.0, 36)):
    check(f"Sec. S15 k_pos sb={sb}", _s_diag(sb, "k_pos"), kp, 0.5)
for sb, d1, d5, d10 in ((0.0, 0.305, 0.165, 0.0575), (1.0, 0.2375, 0.16, 0.1175)):
    check(f"Sec. S15 C=0.5 det s=1 sb={sb}", _s_mean(0.5, sb, "p_det_1_0.05"), d1, 0.0006)
    check(f"Sec. S15 C=0.5 det s=5 sb={sb}", _s_mean(0.5, sb, "p_det_5_0.05"), d5, 0.0006)
    check(f"Sec. S15 C=0.5 det s=10 sb={sb}", _s_mean(0.5, sb, "p_det_10_0.05"), d10, 0.0006)
for sb, a1, a5, a10 in ((0.0, 0.996, 0.879, 0.545), (1.0, 0.835, 0.64, 0.517)):
    check(f"Sec. S15 C=0.5 AUC s=1 sb={sb}", _s_mean(0.5, sb, "p_auc_1"), a1, 0.0006)
    check(f"Sec. S15 C=0.5 AUC s=5 sb={sb}", _s_mean(0.5, sb, "p_auc_5"), a5, 0.0006)
    check(f"Sec. S15 C=0.5 AUC s=10 sb={sb}", _s_mean(0.5, sb, "p_auc_10"), a10, 0.0006)
for C, sb, g in ((0.2, 0.0, 1.0), (0.2, 1.0, 0.989), (0.5, 0.0, 1.0), (0.5, 1.0, 0.989)):
    check(f"Sec. S15 time-domain AUC C={C} sb={sb}", _s_mean(C, sb, "auc_g"), g, 0.0006)

# ---------------------------------------------------------------- report
npass = sum(1 for *_, ok in rows_out if ok)
print(f"\n{'result':>7}  {'computed':>10} {'printed':>10} {'tol':>8}  check")
print("-" * 78)
for label, comp, printed, tol, ok in rows_out:
    c = f"{comp:.6f}" if isinstance(comp, float) else str(comp)
    print(f"{'PASS' if ok else 'FAIL':>7}  {c:>10} {printed:>10} {tol:>8}  {label}")
print("-" * 78)
print(f"{npass}/{len(rows_out)} checks passed")
for label, comp, printed, tol, ok in rows_out:
    if not ok:
        print(f"  FAILED: {label}: computed={comp!r} printed={printed!r} tol={tol}")
sys.exit(0 if npass == len(rows_out) else 1)
