#!/usr/bin/env python
"""All tables of the manuscript, generated from analysis/out/stats.json.
Each table is written twice: tables/<name>.tex (a complete LaTeX float, as \\input by the manuscript) and an entry in tables/tables.json (the same table as a plain grid).
usage: python analysis/make_tables.py

The tables common_other, ranking, fss and robust belong to the supplement (Tables S1-S4); their notes name labels of the article with the
prefix M- and sections of the supplement as sup:... . All other tables belong to the article (Tables I-X); the note of the table recipe
names a section of the supplement with the prefix S-. These labels resolve only inside the manuscript.
"""
import json
from common import *

S = json.load(open(OUT / "stats.json")); TAB.mkdir(exist_ok=True)
J = {}
L30, L60, L120 = 2, 5, 11
EV = dict(nhabe=("20 dBZ", "30 dBZ", "40 dBZ"), sevir=("VIL 16", "VIL 74", "VIL 133", "VIL 181"), taasrad=("20 dBZ", "30 dBZ", "40 dBZ"))
GE = "$\\geq$"


def f3(x, n=3): return "--" if x is None else f"{x:.{n}f}"
def sgn(x, n=3): return "--" if x is None else (f"{0:.{n}f}" if abs(x) < 0.5 * 10 ** -n else (f"$+${x:.{n}f}" if x > 0 else f"$-${-x:.{n}f}"))
def B(s): return f"\\textbf{{{s}}}"
def U(s): return f"\\underline{{{s}}}"
def ev(ds, k): return (GE + EV[ds][k]) if ds != "sevir" else EV[ds][k].replace("VIL ", "VIL" + GE)
def num(n): return f"{n:,}".replace(",", "\\,") if n >= 10000 else str(n)      # IEEE: a thin space only from five digits on
def mk(s, m): return U(B(s)) if m == "bu" else (B(s) if m == "b" else (U(s) if m == "u" else s))


def emit(name, caption, colspec, header, body, wide=False, size="\\scriptsize", sep=2.6, notes=None, stretch=1.0):
    """header/body rows: lists of cells; a cell is a string or (string, span[, align]). Body may hold '\\midrule' or ('group', text)."""
    ncol = sum(1 for c in colspec if c in "lcrp")
    def row(r):
        out = []
        for c in r:
            if isinstance(c, tuple): out.append(f"\\multicolumn{{{c[1]}}}{{{c[2] if len(c) > 2 else 'c'}}}{{{c[0]}}}")
            else: out.append(c)
        return " & ".join(out) + " \\\\"
    lines = [f"\\begin{{table{'*' if wide else ''}}}[!t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{tab:{name}}}", f"{size}\\setlength{{\\tabcolsep}}{{{sep}pt}}\\renewcommand{{\\arraystretch}}{{{stretch}}}",
             f"\\begin{{tabular}}{{{colspec}}}", "\\toprule"]
    for i, r in enumerate(header):
        lines.append(row(r))
        if i < len(header) - 1:   # cmidrules under the spanning cells
            pos = 1; cm = []
            for c in r:
                sp = c[1] if isinstance(c, tuple) else 1
                if sp > 1 and (c[0] if isinstance(c, tuple) else c).strip(): cm.append(f"\\cmidrule(lr){{{pos}-{pos + sp - 1}}}")
                pos += sp
            if cm: lines.append(" ".join(cm))
    lines.append("\\midrule")
    for r in body:
        if r == "\\midrule": lines.append(r)
        elif isinstance(r, tuple) and r[0] == "group": lines.append(f"\\multicolumn{{{ncol}}}{{l}}{{\\textit{{{r[1]}}}}} \\\\")
        else: lines.append(row(r))
    lines += ["\\bottomrule", "\\end{tabular}"]
    if notes: lines.append(f"\\\\[2pt]\\parbox{{{'0.98\\textwidth' if wide else '\\columnwidth'}}}{{\\scriptsize {notes}}}")
    lines.append(f"\\end{{table{'*' if wide else ''}}}")
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")
    J[name] = dict(caption=caption, header=[[list(c) if isinstance(c, tuple) else c for c in r] for r in header], body=[("rule" if r == "\\midrule" else ({"group": r[1]} if isinstance(r, tuple) and r[0] == "group" else [list(c) if isinstance(c, tuple) else c for c in r])) for r in body],
                   notes=notes, wide=wide, ncol=ncol, colspec=colspec)
    print("wrote", name)


def mark_best(rows, cols, lower=(), base_rows=None, nd=None):
    """rows: list of dicts with numeric fields; returns {(i, col): 'b'|'u'|'bu'}: b = best over all rows (ties at the printed precision included),
    u = best among base_rows (indices); a baseline that is also the overall best carries both."""
    out = {}; nd = nd or {}
    for c in cols:
        d = nd.get(c, 3); vals = [(round(r[c], d), i) for i, r in enumerate(rows) if r.get(c) is not None]; pick = min if c in lower else max
        best = pick(v for v, _ in vals)
        for v, i in vals:
            if v == best: out[(i, c)] = "b"
        if base_rows is not None:
            bv = [(v, i) for v, i in vals if i in base_rows]
            if bv:
                bb = pick(v for v, _ in bv)
                for v, i in bv:
                    if v == bb: out[(i, c)] = out.get((i, c), "") + "u"
    return out


# ============================================================================= Table: datasets
def tab_data():
    st = {ds: S[ds] for ds in DATASETS}; br = lambda ds: " / ".join(f"{100 * x[L60]:.2g}" if 100 * x[L60] < 10 else f"{100 * x[L60]:.0f}" for x in st[ds]["op"]["base_rate"])
    body = [
        ["Region", "Southern Vietnam", "Contiguous U.S.", "Italian Alps"],
        ["Product", "single radar, dBZ", "mosaic, VIL", "single radar, dBZ"],
        ["Grid; pixel size", "$330^2$; 0.9 km", "$384^2$; 1 km", "$240^2$; 1 km"],
        ["Scored pixels", f"{100 * st['nhabe']['calib']['mask_frac']:.0f}\\%", "100\\%$^{d}$", f"{100 * st['taasrad']['calib']['mask_frac']:.0f}\\%"],
        ["Training years", "2020--2021$^{a}$", "2017$^{a}$", "2010--2017$^{a}$"],
        ["Validation year$^{b}$", "2022", "2018", "2018"],
        ["Test year", "2023", "2019", "2019"],
        ["Training windows$^{a}$"] + [num(S["cost"][ds]["train_unet"]["train_seqs"]) + " / " + num(S["cost"][ds]["train_" + OURS[ds]]["train_seqs"]) for ds in DATASETS],
        ["Validation windows (days)"] + [num(st[ds]["calib"]["n_hold"]) + f" ({st[ds]['calib']['n_hold_days']})" for ds in DATASETS],
        ["Test windows (days)"] + [num(st[ds]["main"]["n_seq"]) + f" ({st[ds]['main']['n_days']})" for ds in DATASETS],
        ["Event thresholds $\\tau_k$", "20, 30, 40 dBZ", "VIL 16, 74, 133, 181", "20, 30, 40 dBZ"],
        ["Base rates$^{c}$ (\\%)"] + [br(ds) for ds in DATASETS],
        ["Floor before scoring", "$<$10 dBZ $\\to$ 0", "none", "$<$10 dBZ $\\to$ 0"],
    ]
    emit("data", "Datasets and Evaluation Protocol. Every Window Has Four Input Frames and Twelve Target Frames at 10-min Steps", "@{}lccc@{}", [["", "Nha Be", "SEVIR", "TAASRAD19"]], body, size="\\scriptsize", sep=2.0,
         notes="$^{a}$Plain recipe / full recipe, which additionally trains on the days of the validation year that are outside the validation set. $^{b}$Every fifth of the days of this year that have data forms the validation set, used for model selection and calibration. $^{c}$Fraction of scored pixels at or above each threshold at $+$60 min in the test year. $^{d}$No static mask; pixels that the files mark as missing (2.6\\% of the target pixels of the test year) are not scored.")


# ============================================================================= Table: compared methods and cost
def tab_methods():
    c = S["cost"]; g = lambda ds, n, k="sec": c[ds].get(n, {}).get(k)
    def tm(v):
        v = [x for x in v]
        if any(x is None for x in v): return "--"
        if all(x < 1 for x in v): return " / ".join(f"{1000 * x:.0f}" for x in v) + "\\,ms"
        if all(x >= 1 for x in v): return " / ".join(f"{x:.0f}" for x in v) + "\\,s"
        return " / ".join(f"{1000 * x:.0f}\\,ms" if x < 1 else f"{x:.0f}\\,s" for x in v)
    def ms(n): return tm([g(ds, n) for ds in ("nhabe", "sevir")])
    def par(n): v = g("nhabe", n, "params_M"); return "--" if v is None else f"{v:.1f}"
    rows = [("group", "Extrapolation and stochastic methods (pysteps, one CPU core)"),
            ["Persistence", "last frame held", "--", "--"], ["Extrapolation (LK) \\cite{lucas1981,pulkkinen2019pysteps}", "optical flow", "--", ms("lk")], ["S-PROG \\cite{seed2003}", "cascade, AR(2)", "--", ms("sprog")],
            ["ANVIL \\cite{pulkkinen2020anvil}", "VIL-type growth/decay", "--", ms("anvil")], ["LINDA \\cite{pulkkinen2021linda}", "cell-based convolution", "--", ms("linda")], ["STEPS \\cite{bowler2006steps}", "20 stochastic members", "--", ms("steps")],
            ("group", "Network baselines (plain recipe, GPU)"),
            ["ConvLSTM \\cite{shi2015convlstm}", "recurrent", par("convlstm"), ms("convlstm")], ["PredRNN \\cite{wang2017predrnn}", "recurrent", par("predrnn"), ms("predrnn")], ["SimVP \\cite{gao2022simvp}", "convolutional", par("simvp"), ms("simvp")],
            ["RainNet \\cite{ayzel2020rainnet}", "U-Net", par("rainnet"), ms("rainnet")], ["SmaAt-UNet \\cite{trebing2021smaat}", "attention U-Net", par("smaat_unet"), ms("smaat_unet")],
            ["exPreCast \\cite{song2026exprecast}", "transformer", par("exprecast"), ms("exprecast")], ["U-Net \\cite{ronneberger2015unet}", "U-Net (default backbone)", par("unet"), ms("unet")],
            ("group", "Proposed (GPU)"),
            ["RainCatcher, one pass", "dual-head U-Net", par(OURS["nhabe"]), tm([g(ds, OURS[ds]) for ds in ("nhabe", "sevir")])],
            ["RainCatcher, 8-pass TTA", "+ calibration, composite", par(OURS["nhabe"]), tm([g(ds, OURS[ds] + "__cls_qm_tta") for ds in ("nhabe", "sevir")])]]
    emit("methods", "Compared Methods, Trainable Parameters, and Inference Time per Window (All Twelve Lead Times) on Nha Be / SEVIR", "@{}llcc@{}", [["Method", "Type", "Param. (M)", "Time"]], rows, sep=3.0,
         notes="Networks: one RTX 4090, batch of 16 windows, mixed precision (bfloat16). The pysteps methods: wall-clock time of one window on one CPU core. exPreCast has the same network under both of its training recipes.")


# ============================================================================= Tables: main comparison, one per dataset
def tab_main(ds):
    M = S[ds]["main"]; order_c = ["persistence", "lk", "sprog", "anvil", "linda", "steps"]; order_n = ["convlstm", "predrnn", "simvp", "rainnet", "smaat_unet", "exprecast", "exprecast_native", "unet"]
    names = dict(persistence="Persistence", lk="Extrapolation (LK)", sprog="S-PROG", anvil="ANVIL", linda="LINDA", steps="STEPS, ens. mean", convlstm="ConvLSTM", predrnn="PredRNN", simvp="SimVP", rainnet="RainNet", smaat_unet="SmaAt-UNet",
                 exprecast="exPreCast", exprecast_native="exPreCast, native", unet="U-Net")
    cols = ["csiL30", "csiL60", "csiL120", "csiM60", "csiH30", "csiH60"]
    rows = [(names[k], M["plain"][k]) for k in order_c + order_n if k in M["plain"]] + [("RainCatcher, unit bias", M["decode"]["comp_b1"]), ("RainCatcher, CSI-opt.", M["ours"])]
    flat = [{**{c: r[c]["v"] for c in cols}, "mae60": r["mae60"]["v"], "bias": r["biasM60"]} for _, r in rows]
    nb = len(rows) - 2; marks = mark_best(flat, cols + ["mae60"], lower=("mae60",), base_rows=set(range(nb)), nd=dict(mae60=2))
    body = []; nsig = nlow = 0
    for i, (lab, r) in enumerate(rows):
        if i == 0: body.append(("group", "Extrapolation and stochastic methods"))
        if i == len(order_c): body.append(("group", "Network baselines (plain recipe unless marked native)"))
        if i == nb: body.append(("group", "Proposed"))
        cells = [lab]
        for c in cols + ["mae60"]:
            v = flat[i][c]; s = f3(v, 2 if c == "mae60" else 3); m = marks.get((i, c))
            s = mk(s, m)
            if i < nb and c in r and isinstance(r[c], dict) and r[c].get("sig") is False: s += "$^{\\circ}$"; nsig += 1
            if i < nb and c == "mae60" and r[c].get("sig") and r[c]["d"] < 0: s += "$^{\\dagger}$"; nlow += 1
            cells.append(s)
        cells.insert(7, f3(flat[i]["bias"], 2)); body.append(cells)
    o = M["ours"]; body.append(["\\quad $\\pm$ (95\\% CI)"] + [f3((o[c]["hi"] - o[c]["lo"]) / 2, 3) for c in cols] + [""] + [f3((o["mae60"]["hi"] - o["mae60"]["lo"]) / 2, 2)])
    e = EV[ds]; unit = "VIL" if ds == "sevir" else "dBZ"; t = [x.replace(" dBZ", "").replace("VIL ", "") for x in e]
    head = [["", (f"CSI$_{{{t[0]}}}$", 3), (f"CSI$_{{{t[1]}}}$", 1), (f"CSI$_{{{t[2]}}}$", 2), (f"Bias$_{{{t[1]}}}$", 1), ("MAE", 1)],
            ["Lead time (min)", "30", "60", "120", "60", "30", "60", "60", "60"]]
    cap = {"nhabe": "Nha Be, Test Year 2023", "sevir": "SEVIR, Test Year 2019", "taasrad": "TAASRAD19, Test Year 2019"}[ds]
    n = num(M["n_seq"])
    note = "Bold: best; underlined: best baseline. " + ("$^{\\circ}$Paired difference to RainCatcher (CSI-optimal) not significant (95\\% day-block bootstrap interval contains zero); all other differences are significant"
                                                         if nsig else "All paired differences between the baselines and RainCatcher (CSI-optimal) are significant (95\\% day-block bootstrap)")
    note += "." + (" $^{\\dagger}$MAE significantly lower than that of RainCatcher (CSI-optimal)." if nlow else "") + " $\\pm$: half-width of the 95\\% day-block bootstrap interval of the row above."
    emit(f"main_{ds}", f"Results on {cap} ({n} Windows on {M['n_days']} Days). Subscripts Are Event Thresholds in {'VIL Units' if ds == 'sevir' else 'dBZ'}; Bias Is the Frequency Bias; MAE Is in {'VIL Units' if ds == 'sevir' else 'dBZ'}", "@{}lcccccccc@{}", head, body, sep=3.0,
         notes=note)


# ============================================================================= Table: network baselines at a common operating point
def tab_common():
    order = ["convlstm", "predrnn", "simvp", "rainnet", "smaat_unet", "exprecast", "exprecast_native", "unet"]; cols = ["csiL60", "csiM60", "csiH60"]
    labs = [S["nhabe"]["qm"]["rows"][k]["label"] for k in order] + ["Regression head + QM$^{a}$", "RainCatcher, unit bias", "RainCatcher, CSI-opt."]; nb = len(order); R, marks = {}, {}
    for ds in DATASETS:
        R[ds] = [S[ds]["qm"]["rows"][k] for k in order] + [S[ds]["main"]["decode"]["reg_qm_tta"], S[ds]["main"]["decode"]["comp_b1"], S[ds]["main"]["ours"]]
        flat = [{**{c: r[c]["v"] for c in cols}, "mae60": r["mae60"]["v"]} for r in R[ds]]
        marks[ds] = mark_best(flat, cols + ["mae60"], lower=("mae60",), base_rows=set(range(nb)), nd=dict(mae60=2))
    body = []; nns = nbet = nreg = nregb = 0
    for i, lab in enumerate(labs):
        if i == 0: body.append(("group", "Network baselines after quantile mapping"))
        if i == nb: body.append(("group", "Proposed network (full recipe)"))
        cells = ["\\;" + lab]
        for ds in DATASETS:
            r = R[ds][i]
            def cell(c):
                nonlocal nns, nbet, nreg, nregb
                s = mk(f3(r[c]["v"], 2 if c == "mae60" else 3), marks[ds].get((i, c)))
                if i == nb:     # regression head of the same network: paired difference, unit-bias composite minus regression head
                    p = S[ds]["main"]["pairs"]["comp_b1-reg_qm_tta"][c]
                    if not p["sig"]: s += "$^{\\circ}$"; nreg += 1
                    elif not ((p["d"] < 0) if c == "mae60" else (p["d"] > 0)): s += "$^{\\uparrow}$"; nregb += 1      # the regression head is significantly better
                if i < nb:      # paired difference to the unit-bias composite, d_b1 = baseline minus RainCatcher
                    better = r[c]["d_b1"] < 0 if c == "mae60" else r[c]["d_b1"] > 0
                    if not r[c]["sig_b1"]: s += "$^{\\circ}$"; nns += 1
                    elif better: s += "$^{\\uparrow}$"; nbet += 1
                return s
            cells += [cell(c) for c in cols] + [f3(r["biasM60"], 2), f3(r["biasH60"], 2), cell("mae60")]
        body.append(cells)
    tv = lambda ds, k: EV[ds][k].replace(" dBZ", "").replace("VIL ", "")
    head = [[""] + [(DSNAME[ds] + (" (thresholds in VIL units)" if ds == "sevir" else " (thresholds in dBZ)"), 6) for ds in DATASETS], [""] + [x for ds in DATASETS for x in (("CSI", 3), ("Bias", 2), ("MAE", 1))],
            ["Method"] + [x for ds in DATASETS for x in (GE + tv(ds, 0), GE + tv(ds, 1), GE + tv(ds, 2), GE + tv(ds, 1), GE + tv(ds, 2), "")]]
    note = "Each baseline output is quantile-mapped, per lead time, on the same validation set and with the same procedure as the regression head of RainCatcher. Bold: best; underlined: best baseline. QM: quantile mapping. "
    note += "$^{a}$Regression head of the RainCatcher network with test-time augmentation after the same quantile mapping [row~(5) of Table~\\ref{tab:ladder}]; its unmarked CSI and MAE entries are significantly worse than those of RainCatcher (unit bias). "
    if nns or nreg: note += "$^{\\circ}$Paired difference to RainCatcher (unit bias) not significant. "
    if nbet or nregb: note += "$^{\\uparrow}$Significantly better than RainCatcher (unit bias). "
    note += ("All other" if nns or nbet else "All") + " CSI and MAE entries of the baselines are significantly worse than those of RainCatcher (unit bias) in a paired day-block bootstrap (95\\%). Bias: frequency bias. MAE in dBZ (VIL units on SEVIR)."
    emit("common", "Network Baselines at a Common Operating Point ($+$60 min): Every Baseline After Quantile Mapping on the Validation Set, Compared With RainCatcher", "@{}l" + "cccccc" * 3 + "@{}", head, body, wide=True, sep=2.9, notes=note)


# ============================================================================= Table (supplement): quantile-mapped baselines in the three columns of Tables III-V that Table VI does not show
def tab_common_other():
    order = ["convlstm", "predrnn", "simvp", "rainnet", "smaat_unet", "exprecast", "exprecast_native", "unet"]; cols = ["csiL30", "csiL120", "csiH30"]; bias = ["biasL30", "biasL120", "biasH30"]
    six = ["csiL30", "csiL60", "csiL120", "csiM60", "csiH30", "csiH60"]
    labs = [S["nhabe"]["qm"]["rows"][k]["label"] for k in order] + ["Regression head + QM$^{a}$", "RainCatcher, unit bias", "RainCatcher, CSI-opt."]; nb = len(order); R, marks = {}, {}
    holm = {v: {(ds, b, c) for ds, b, c, *_ in S["multi"][f"qm_{v}"]["six"]["not_sig"]} for v in ("b1", "opt")}      # not significant after the Holm correction
    for ds in DATASETS:
        R[ds] = [S[ds]["qm"]["rows"][k] for k in order] + [S[ds]["main"]["decode"]["reg_qm_tta"], S[ds]["main"]["decode"]["comp_b1"], S[ds]["main"]["ours"]]
        marks[ds] = mark_best([{c: r[c]["v"] for c in cols} for r in R[ds]], cols, base_rows=set(range(nb)))
    n = dict(ns_b1=0, ns_opt=0, up=0, holm_b1=0, holm_opt=0, reg=0); body = []
    for i, lab in enumerate(labs):
        if i == 0: body.append(("group", "Network baselines after quantile mapping"))
        if i == nb: body.append(("group", "Proposed network (full recipe)"))
        cells = ["\\;" + lab]
        for ds in DATASETS:
            r = R[ds][i]
            def cell(c):
                s = mk(f3(r[c]["v"]), marks[ds].get((i, c))); sup = ""
                if i == nb:     # regression head of the same network: paired difference, unit-bias composite minus regression head
                    p = S[ds]["main"]["pairs"]["comp_b1-reg_qm_tta"][c]
                    if not p["sig"]: sup += "\\circ"; n["reg"] += 1
                    elif p["d"] < 0: sup += "\\uparrow"; n["reg"] += 1
                if i < nb:      # d_b1 and d: baseline minus RainCatcher (unit bias; CSI-optimal)
                    key = (ds, order[i], c)
                    if not r[c]["sig_b1"]: sup += "\\circ"; n["ns_b1"] += 1
                    elif r[c]["d_b1"] > 0: sup += "\\uparrow"; n["up"] += 1
                    elif key in holm["b1"]: sup += "b"; n["holm_b1"] += 1
                    if not r[c]["sig"]: sup += "\\dagger"; n["ns_opt"] += 1
                    else:
                        assert r[c]["d"] < 0, ("a baseline is significantly better than RainCatcher (CSI-optimal)", key)
                        assert key not in holm["opt"], ("significant for the CSI-optimal variant by the interval but not after the Holm correction: add a mark", key)
                return s + (f"$^{{{sup}}}$" if sup else "")
            cells += [cell(c) for c in cols] + [f3(r[b], 2) for b in bias]
        body.append(cells)
    # the counts that the note states: this table and Table VI together are the six columns of Tables III-V
    tot = {v: sum(S[ds]["qm"]["rows"][k][c][f] and S[ds]["qm"]["rows"][k][c][g] < 0 for ds in DATASETS for k in order for c in six) for v, f, g in (("b1", "sig_b1", "d_b1"), ("opt", "sig", "d"))}
    at60 = {v: sum(S[ds]["qm"]["rows"][k][c][f] and S[ds]["qm"]["rows"][k][c][g] < 0 for ds in DATASETS for k in order for c in six if c.endswith("60")) for v, f, g in (("b1", "sig_b1", "d_b1"), ("opt", "sig", "d"))}
    hs = {v: S["multi"][f"qm_{v}"]["six"]["holm_ours_better"] for v in ("b1", "opt")}
    assert at60 == dict(b1=72, opt=72) and tot["b1"] == 72 - n["ns_b1"] - n["up"] + 72 and tot["opt"] == 144 - n["ns_opt"] and all(S["multi"][f"qm_{v}"]["six"]["n"] == 144 for v in ("b1", "opt")), (at60, tot, n)
    assert all(c in cols for v in holm for _, _, c in holm[v]), "a comparison at 60 min is not significant after the Holm correction: Table VI needs a mark"
    tv = lambda ds, k: EV[ds][k].replace(" dBZ", "").replace("VIL ", "")
    head = [[""] + [(DSNAME[ds] + (" (thresholds in VIL units)" if ds == "sevir" else " (thresholds in dBZ)"), 6) for ds in DATASETS], [""] + [x for ds in DATASETS for x in (("CSI", 3), ("Bias", 3))],
            ["Threshold"] + [x for ds in DATASETS for x in (GE + tv(ds, 0), GE + tv(ds, 0), GE + tv(ds, 2)) * 2], ["Lead time (min)"] + ["30", "120", "30"] * 6]
    note = ("The three CSI columns of Tables~\\ref{M-tab:main_nhabe}--\\ref{M-tab:main_taasrad} that Table~\\ref{M-tab:common} does not show: the light event at 30 and 120~min and the heavy event at 30~min. "
            "Each baseline output is quantile-mapped as in Table~\\ref{M-tab:common}. Bold: best; underlined: best baseline. QM: quantile mapping. Bias: frequency bias. "
            "$^{a}$Regression head of the RainCatcher network with test-time augmentation after the same quantile mapping; ")
    note += ("its unmarked CSI entries are significantly lower than those of RainCatcher (unit bias). " if n["reg"] else "its CSI entries are significantly lower than those of RainCatcher (unit bias). ")
    if n["ns_b1"] or n["reg"]: note += "$^{\\circ}$Paired difference to RainCatcher (unit bias) not significant. "
    if n["ns_opt"]: note += "$^{\\dagger}$Paired difference to RainCatcher (CSI-optimal) not significant. "
    if n["up"] or n["reg"]: note += "$^{\\uparrow}$Significantly better than RainCatcher (unit bias). "
    if n["holm_b1"]: note += "$^{b}$Significantly lower than RainCatcher (unit bias) by the 95\\% interval but not after the Holm correction. "
    note += (f"All other CSI entries of the baselines are significantly lower than those of both RainCatcher variants in a paired day-block bootstrap (95\\%). With the 72 comparisons of Table~\\ref{{M-tab:common}}, "
             f"which are significant for both variants, this gives {tot['b1']} of 144 significant comparisons for the unit-bias variant and {tot['opt']} for the CSI-optimal variant ({hs['b1']} and {hs['opt']} after the Holm correction).")
    emit("common_other", "Network Baselines at a Common Operating Point at the Other Lead Times of the Main Tables: Every Baseline After Quantile Mapping on the Validation Set, Compared With RainCatcher",
         "@{}l" + "cccccc" * 3 + "@{}", head, body, wide=True, sep=2.9, notes=note)


# ============================================================================= Table: equal treatment
def tab_equal():
    order = ["unet", "simvp", "smaat_unet", "rainnet", "convlstm", "exprecast"]; tags = ["L60", "M60", "H60"]; body = []
    best = {}
    for ds in DATASETS:
        for t in tags: best[(ds, t)] = max(round(S[ds]["main"]["equal"][b][f"full_{t}"], 3) for b in order)
    for b in order:
        cells = [S["nhabe"]["main"]["equal"][b]["label"], f3(S["cost"]["nhabe"].get(b, {}).get("params_M"), 1)]
        for ds in DATASETS:
            e = S[ds]["main"]["equal"][b]
            for t in tags:
                full = f3(e[f"full_{t}"]); full = B(full) if round(e[f"full_{t}"], 3) == best[(ds, t)] else full
                if b != "unet":
                    g = e[f"gap_{t}"]; full += "$^{\\circ}$" if not g["sig"] else ("$^{\\uparrow}$" if g["d"] > 0 else "")
                cells += [f3(e[f"plain_{t}"]), full]
        body.append(cells)
    head = [["", ""] + [(DSNAME[ds], 6) for ds in DATASETS], ["", ""] + [(ev(ds, k), 2) for ds in DATASETS for k in range(3)], ["Backbone", "Param. (M)"] + ["plain", "full"] * 9]
    emit("equal", "Equal-Treatment Experiment: CSI at $+$60 min of Six Backbones Under the Plain Recipe (Raw Regression Output) and Under the Full RainCatcher Recipe and Decoding", "@{}lc" + "cc" * 9 + "@{}", head, body, wide=True, sep=2.9,
         notes="Bold: best backbone under the full recipe. $^{\\circ}$Paired difference to the U-Net backbone under the full recipe not significant; "
               + ("$^{\\uparrow}$significantly better than the U-Net backbone; " if any("uparrow" in c for r in body for c in r) else "")
               + "unmarked full-recipe entries of the other backbones are significantly lower (95\\% day-block bootstrap).")


# ============================================================================= Table: decoding ladder
def tab_ladder():
    rows = [("group", "Plain U-Net (regression only, plain recipe)"), ("plain", "\\;(1) raw output, cut at $\\tau_k$"), ("plain_qm", "\\;(2) + quantile mapping"),
            ("group", "RainCatcher network (dual head, full recipe)"), ("reg", "\\;(3) regression head, one pass"), ("reg_tta", "\\;(4) + 8-pass TTA"), ("reg_qm_tta", "\\;(5) + quantile mapping"),
            ("comp_p50", "\\;(6) composite, $\\bar p\\geq 0.5$"), ("comp_b1", "\\;(7) composite, unit-bias $p^{\\rm b}$"), ("comp", "\\;(8) composite, CSI-optimal $p^{\\star}$")]
    body = []; ndown = 0
    for r in rows:
        if r[0] == "group": body.append(r); continue
        key, lab = r; cells = [lab]
        for ds in DATASETS:
            d = S[ds]["main"]["decode"][key]; P = S[ds]["main"]["pairs"]
            for c in ("csiL60", "csiM60", "csiH60"):
                s = f3(d[c]["v"])
                if key in ("comp", "comp_b1"):
                    pr = P[f"{key}-reg_qm_tta"][c]; s += "$^{*}$" if pr["sig"] and pr["d"] > 0 else ("$^{\\downarrow}$" if pr["sig"] else ""); ndown += bool(pr["sig"] and pr["d"] <= 0)
                cells.append(s)
            cells += [f3(d["biasM60"], 2), f3(d["biasH60"], 2), f3(d["mae60"]["v"], 2)]
        body.append(cells)
    tv = lambda ds, k: EV[ds][k].replace(" dBZ", "").replace("VIL ", "")
    head = [[""] + [(DSNAME[ds] + (" (thresholds in VIL units)" if ds == "sevir" else " (thresholds in dBZ)"), 6) for ds in DATASETS], [""] + [x for ds in DATASETS for x in (("CSI", 3), ("Bias", 2), ("MAE", 1))],
            ["Decoding"] + [x for ds in DATASETS for x in (GE + tv(ds, 0), GE + tv(ds, 1), GE + tv(ds, 2), GE + tv(ds, 1), GE + tv(ds, 2), "")]]
    emit("ladder", "Where the Skill Comes From: The Same Two Networks Under Eight Decodings ($+$60 min). Rows (1)--(2) and (4)--(5) Change Only the Operating Point; (2) $\\to$ (5) Changes the Training Recipe (With Test-Time Augmentation); (5) $\\to$ (7) Replaces the Ranking Statistic at the Same Nominal Bias; (7) $\\to$ (8) Moves to the CSI-Optimal Level", "@{}l" + "cccccc" * 3 + "@{}", head, body, wide=True, sep=2.5,
         notes=("$^{*}$CSI of rows (7) and (8) significantly higher" + (", $^{\\downarrow}$significantly lower," if ndown else "") + " than that of row (5) in a paired day-block bootstrap (95\\%); unmarked entries of these rows do not differ significantly from row (5). Bias: frequency bias. MAE in dBZ (VIL units on SEVIR)."))


# ============================================================================= Table: ranking statistic at matched operating points
def tab_ranking():
    body = []
    for ds in DATASETS:
        body.append(("group", DSNAME[ds]))
        for k in range(len(THR[ds])):
            cells = ["\\;" + ev(ds, k), (lambda b: f"{b:.2g}" if b < 10 else f"{b:.0f}")(100 * S[ds]["op"]["base_rate"][k][L60])]
            for pair in ("cls_b1-reg_b1", "reg_b1-plain_b1"):
                for L in (L30, L60, L120):
                    d = S[ds]["op"]["cells"][f"{k}_{L}"]["diff"][pair]; cells.append(sgn(d["d"]) + ("" if d["sig"] else "$^{\\circ}$"))
            body.append(cells)
    head = [["", "Base", ("Classifier $-$ regression", 3), ("Full $-$ plain recipe", 3)], ["Event", "rate (\\%)", "30", "60", "120", "30", "60", "120"]]
    emit("ranking", "Ranking Skill at a Common Operating Point: CSI Differences With Every Field Thresholded for Unit Frequency Bias (Thresholds Fitted on the Validation Set), at $+$30, $+$60, and $+$120 min", "@{}lccccccc@{}", head, body, sep=3.2,
         notes="Left block: exceedance probability minus the regression head of the same network (both with test-time augmentation). Right block: that regression head minus the output of the plain U-Net, i.e., the effect of the full recipe and of the test-time augmentation on the ranking by the regression output. "
               "$^{\\circ}$Not significant (95\\% paired day-block bootstrap).")


# ============================================================================= Table: other thresholds and neighbourhood scores
def tab_fss():
    meth = [("persistence", "Persistence"), ("lk", "Extrapolation (LK)"), ("sprog", "S-PROG"), ("anvil", "ANVIL"), ("linda", "LINDA"), ("steps", "STEPS, ens. mean"), ("unet", "Plain U-Net"), ("unet_qm", "Plain U-Net + QM"),
            ("reg_qm_tta", "Regression head + QM$^{a}$"), ("ours_b1", "RainCatcher, unit bias"), ("ours", "RainCatcher, CSI-opt.")]
    body = []; sc_i = [0, 2, 4, 5]
    for ds in ("nhabe", "taasrad", "sevir"):
        T = S[ds]["thr"]; thr = T["thr"]
        if ds == "sevir": ci_ = list(range(6)); fi = [thr.index(74.0), thr.index(133.0)]; lab = f"SEVIR: CSI at VIL{GE}16 / 74 / 133 / 160 / 181 / 219; FSS at VIL{GE}74 and VIL{GE}133"
        else: ci_ = [thr.index(x) for x in (18.2, 27.8, 34.2, 39.0, 43.8)]; fi = [thr.index(30.0), thr.index(40.0)]; lab = f"{DSNAME[ds]}: CSI at 0.5 / 2 / 5 / 10 / 20 mm\\,h$^{{-1}}$; FSS at {GE}30 dBZ and {GE}40 dBZ"
        body.append(("group", lab))
        vals = {m: [T["csi60"][m][i] for i in ci_] + [T["fss60"][m][t][s] for t in fi for s in sc_i] for m, _ in meth}; n = len(next(iter(vals.values())))
        best = [max(round(vals[m][j], 3) for m, _ in meth) for j in range(n)]
        for m, labm in meth:
            cells = ["\\;" + labm] + [(B(f3(v)) if round(v, 3) == b else f3(v)) for v, b in zip(vals[m], best)]
            if ds != "sevir": cells.insert(6, "")
            body.append(cells)
    head = [["", ("CSI at $+$60 min", 6), ("FSS, middle event", 4), ("FSS, heavy event", 4)], ["Neighborhood (pixels)", "", "", "", "", "", "", "1", "5", "17", "33", "1", "5", "17", "33"]]
    emit("fss", "CSI at $+$60 min for Thresholds Outside the Calibrated Events (Rain-Rate Thresholds Through the Marshall--Palmer Relation; on SEVIR, the Six Standard Levels, of Which 160 and 219 Are Not Calibrated) and Fractions Skill Score (FSS) at $+$60 min for Four Neighborhood Sizes", "@{}l" + "c" * 14 + "@{}", head, body, wide=True, sep=3.4,
         notes="Bold: best in column within a dataset. QM: quantile mapping fitted on the validation set. $^{a}$Regression head of the RainCatcher network with test-time augmentation. One pixel is 0.9 km on Nha Be and 1 km on SEVIR and TAASRAD19. "
               "The CSI values at the uncalibrated thresholds are not at matched frequency bias (Section~\\ref{sup:offgrid}).")


# ============================================================================= Table: probabilistic verification
def tab_prob():
    body = []; nns = 0; approx = []
    for ds in DATASETS:
        P = S[ds]["thr"]["prob"]; ex = P["steps"]["exact"]; body.append(("group", DSNAME[ds] + ("" if ex else "$^{c}$")))
        if not ex: approx.append(DSNAME[ds])
        for k, t in enumerate(P["steps"]["prob_thr"]):
            o, s = P["ours"], P["steps"]; sig = P["brier_diff_sig"][k][L60]; nns += not sig
            better = lambda a, b, n: (B(f3(a, n)) if round(a, n) > round(b, n) else f3(a, n))
            body.append(["\\;" + ev(ds, k), better(o["bss"][k][L60], s["bss"][k][L60], 2), (f3(s["bss"][k][L60], 2) if s["bss"][k][L60] >= 0 else f"$-${-s['bss'][k][L60]:.2f}") + ("" if sig else "$^{\\circ}$"),
                         f"{1000 * o['rel_unc'][k][L60]:.1f}", (f"{1000 * s['rel_unc'][k][L60]:.0f}" if ex else "--"),
                         better(o["auc"][k][L60], s["auc"][k][L60], 3), f3(s["auc"][k][L60]), better(o["oracle_csi"][k][L60], s["oracle_csi"][k][L60], 3), f3(s["oracle_csi"][k][L60])])
    head = [["", ("BSS", 2), ("Reliability$^{a}$", 2), ("ROC area", 2), ("Best CSI$^{b}$", 2)], ["Event", "Proposed", "STEPS", "Proposed", "STEPS", "Proposed", "STEPS", "Proposed", "STEPS"]]
    note = ("BSS: Brier skill score against the sample climatology. $^{a}$Reliability term of the Brier score relative to its uncertainty term, in units of $10^{-3}$ (20 probability bins for RainCatcher, the 21 member counts for STEPS); "
            "it is the gain in BSS that a recalibration of these bins (member counts) would bring. $^{b}$Highest CSI over all thresholds of the probability (steps of 0.001 for RainCatcher, 1 to 20 members for STEPS), chosen on the test set itself and therefore an upper bound for either system. ")
    if approx: note += "$^{c}$STEPS on " + " and ".join(approx) + ": ROC area and best CSI from the thresholds evaluated by the project scorer (at least 2, 3, 5, 6, 7, 9, 10, 12, 14, 15, 17, and 19 of the 20 members). "
    note += ("$^{\\circ}$Brier-score difference not significant." if nns else "Every Brier-score difference is significant (95\\% paired day-block bootstrap).")
    emit("prob", "Probabilistic Verification at $+$60 min: Exceedance Head of RainCatcher (Mean of Eight Dihedral Passes) Against the Member Fraction of a 20-Member STEPS Ensemble", "@{}lcccccccc@{}", head, body, sep=2.3, notes=note)


# ============================================================================= Table: recipe ablation (Nha Be)
def tab_recipe():
    A = S["ablations"]; v3, imp = A["v3"], A["imp"]
    def r(src, key, lab, qkey):
        T = v3 if src == "v3" else imp; d, q = T[key], T[qkey]
        return [lab, f3(d["csi20_60"]), f3(d["csi30_60"]), f3(d["csi40_30"]), f3(d["mae_60"], 2), f3(q["csi30_60"]), f3(q["csi40_30"])]
    body = [("group", "Cumulative changes to the plain U-Net"),
            r("imp", "ref:unet", "\\;plain recipe (8 epochs, 2020--21)", "unet_qm"), r("imp", "unet_aug", "\\;+ dihedral augmentation", "unet_aug_qm"), r("imp", "unet_aug16", "\\;+ epochs: 8 $\\to$ 16", "unet_aug16_qm"),
            r("imp", "unet_2022_aug16", "\\;+ non-validation days of 2022", "unet_2022_aug16_qm"),
            r("v3", "v3_ema", "\\;+ weight averaging (EMA)", "v3_ema__qm_tta"), r("v3", "v3_cls", "\\;+ exceedance head", "v3_cls__qm_tta"), r("v3", "v3_cls_e32", "\\;+ epochs: 16 $\\to$ 32 \\textit{(RainCatcher)}", "v3_cls_e32__qm_tta"),
            r("v3", "v3_cls_e64", "\\;+ epochs: 32 $\\to$ 64", "v3_cls_e64__qm_tta"),
            ("group", "Alternatives not adopted (relative to the row they modify)"),
            r("imp", "unet_nin6", "\\;six input frames$^{a}$", "unet_nin6_qm"), r("imp", "unet_w16", "\\;intensity weight $1+16y$$^{a}$", "unet_w16_qm"), r("imp", "unet_csi", "\\;soft-CSI loss$^{a}$", "unet_csi_qm"),
            r("imp", "unet_big_aug", "\\;wider U-Net (44\\,M parameters)$^{b}$", "unet_big_aug_qm"),
            r("v3", "v3_tod", "\\;time-of-day and season inputs$^{c}$", "v3_tod__qm_tta"), r("v3", "v3_ms", "\\;multi-scale pooled loss$^{c}$", "v3_ms__qm_tta"), r("v3", "v3_adv", "\\;advected frames as inputs$^{c}$", "v3_adv__qm_tta"),
            r("v3", "v3_motion", "\\;Lagrangian residual output$^{c}$", "v3_motion__qm_tta")]
    head = [["", ("Raw output", 4), ("After QM$^{d}$", 2)], ["Training variant", "CSI$_{20}$", "CSI$_{30}$", "CSI$_{40}$", "MAE", "CSI$_{30}$", "CSI$_{40}$"]]
    emit("recipe", "Training-Recipe Ablation on Nha Be: Regression Output Before and After Quantile Mapping (QM). CSI$_{20}$, CSI$_{30}$, and MAE at $+$60 min; CSI$_{40}$ at $+$30 min", "@{}lcccccc@{}", head, body, sep=3.4,
         notes="$^{a}$Modifies the plain recipe. $^{b}$Modifies the augmentation row. $^{c}$Modifies the weight-averaging row. $^{d}$From the development-time evaluation runs; from the weight-averaging row downward and in the rows marked $c$, "
               "with test-time augmentation. The first row reads 0.310 here and 0.307 in Table~\\ref{tab:ladder}, which was recomputed with the final calibration code. Each row is a single run (seed spreads in Section~\\ref{S-sup:ablation}).")


# ============================================================================= Table: robustness (seeds, leave-one-year-out)
def tab_robust():
    body = [("group", "Three training seeds, composite (min--max)")]
    for ds in DATASETS:
        sd = S[ds]["seeds"]; cells = ["\\;" + DSNAME[ds], num(S[ds]["main"]["n_seq"])]
        for c in ("csiL60", "csiM60", "csiH60"):
            v = [sd[k][c] for k in ("0", "1", "2")]; cells.append(f"{min(v):.3f}--{max(v):.3f}")
        body.append(cells)
    body.append(("group", "Three training seeds, single-head U-Net on Nha Be$^{b}$ (min--max)"))
    for key, lab in (("raw", "raw output"), ("qm", "after quantile mapping")):
        v = [[r[f"{t}_60"]["csi"] for r in S["ablations"]["seeds"][key]] for t in (20, 30, 40)]
        body.append(["\\;" + lab, num(S["nhabe"]["main"]["n_seq"])] + [f"{min(x):.3f}--{max(x):.3f}" for x in v])
    bs = S.get("bseeds") or {}
    if bs:
        for ds in DATASETS:
            if ds not in bs: continue
            assert len(bs[ds]) == 3, (ds, sorted(bs[ds]))
            body.append(("group", "Three training seeds, plain U-Net on " + DSNAME[ds] + "$^{c}$ (min--max)"))
            for key, lab in (("raw", "raw output"), ("qm", "after quantile mapping")):
                v = [[bs[ds][k][c][key] for k in sorted(bs[ds])] for c in ("csiL60", "csiM60", "csiH60")]
                body.append(["\\;" + lab, num(S[ds]["main"]["n_seq"])] + [f"{min(x):.3f}--{max(x):.3f}" for x in v])
    body.append(("group", "Leave-one-year-out on Nha Be: RainCatcher (gain over the plain U-Net)"))
    for yr in ("2020", "2021", "2022", "2023"):
        o = S["loyo"][yr]; cells = [f"\\;test year {yr}", num(o["n_seq"])]
        for c in ("csiL60", "csiM60", "csiH60"): cells.append(f"{o[c]['ours']:.3f} ({sgn(o[c]['d'])})")
        body.append(cells)
    head = [["", "Test", ("CSI at $+$60 min", 3)], ["Experiment", "windows", f"{GE}20 dBZ$^{{a}}$", f"{GE}30 dBZ$^{{a}}$", f"{GE}40 dBZ$^{{a}}$"]]
    emit("robust", "Robustness to the Training Seed and to the Choice of Test Year", "@{}lcccc@{}", head, body, sep=3.0,
         notes="$^{a}$VIL 16, 74, and 133 on SEVIR. $^{b}$Third row of Table~\\ref{M-tab:recipe} (training years only, augmentation, 16 epochs, no weight averaging), development-time evaluation. " + ("$^{c}$The U-Net of Tables~\\ref{M-tab:main_sevir}--\\ref{M-tab:common} (plain recipe) and two further seeds of it. " if bs else "") + "Every leave-one-year-out gain is significant (95\\% paired day-block bootstrap). In each fold, two of the other years are training years, and every fifth of the days with data of the third (2023, or 2022 when 2023 is tested) forms the validation set; "
               "the network, the quantile maps, and the thresholds are refitted without access to the test year.")


if __name__ == "__main__":
    tab_data(); tab_methods(); [tab_main(ds) for ds in DATASETS]; tab_common(); tab_common_other(); tab_equal(); tab_ladder(); tab_ranking(); tab_fss(); tab_prob(); tab_recipe(); tab_robust()
    json.dump(J, open(TAB / "tables.json", "w"), indent=1); print("saved", TAB / "tables.json")
