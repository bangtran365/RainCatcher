#!/usr/bin/env python
"""All numbers quoted in the manuscript, computed from the stored per-sequence score files and the decoding-study histograms.
Writes analysis/out/stats.json (nested dict) and prints a readable report (analysis/out/stats_report.txt).
usage: python analysis/make_stats.py
"""
import json, re, io, contextlib
import pandas as pd
from common import *

S = {}
L30, L60, L120 = 2, 5, 11
PLAIN = [("persistence", "Persistence"), ("lk", "LK extrapolation"), ("sprog", "S-PROG"), ("anvil", "ANVIL"), ("linda", "LINDA"), ("steps", "STEPS (mean of 20)"),
         ("convlstm", "ConvLSTM"), ("predrnn", "PredRNN"), ("simvp", "SimVP"), ("exprecast_native", "exPreCast (own recipe)"), ("exprecast", "exPreCast"),
         ("rainnet", "RainNet"), ("smaat_unet", "SmaAt-UNet"), ("unet", "U-Net")]
FULL = [("convlstm_full__cls_qm_tta", "ConvLSTM"), ("simvp_full__cls_qm_tta", "SimVP"), ("exprecast_full__cls_qm_tta", "exPreCast"), ("rainnet_full__cls_qm_tta", "RainNet"),
        ("smaat_full__cls_qm_tta", "SmaAt-UNet")]
BACKBONES = [("unet", None, "U-Net"), ("simvp", "simvp_full__cls_qm_tta", "SimVP"), ("smaat_unet", "smaat_full__cls_qm_tta", "SmaAt-UNet"), ("rainnet", "rainnet_full__cls_qm_tta", "RainNet"),
             ("convlstm", "convlstm_full__cls_qm_tta", "ConvLSTM"), ("exprecast", "exprecast_full__cls_qm_tta", "exPreCast")]
DECODE = [("@plain", "Plain U-Net, raw output"), ("@plain_qm", "Plain U-Net + QM"), ("@reg", "Regression head, one pass"), ("@reg_tta", "Regression head + TTA"),
          ("@reg_qm_tta", "Regression head + QM + TTA"), ("@comp_p50", "Composite, p = 0.5"), ("@comp_b1", "Composite, unit-bias thresholds"),
          ("@comp", "Composite, CSI-optimal thresholds"), ("@comp_fine", "Composite, CSI-optimal, 0.001 grid"), ("@comp_notta", "Composite, CSI-optimal, one pass"),
          ("@comp_noqm", "Composite, CSI-optimal, no QM")]


def r3(x): return None if x is None or (isinstance(x, (float, np.floating)) and np.isnan(x)) else round(float(x), 6)


def cell(ds, res, name, lead, t=None, ref=None):
    """value, CI and (optionally) the paired difference to ref."""
    v, lo, hi = val_ci(res, name, lead, t, ds); out = dict(v=r3(v), lo=r3(lo), hi=r3(hi))
    if ref is not None and ref is not res:
        d, dlo, dhi, sig = paired(res, ref, name, lead, t, ds); out.update(d=r3(d), dlo=r3(dlo), dhi=r3(dhi), sig=sig)
    return out


def row(ds, res, ref=None):
    """The standard table row: CSI light @30/60/120, CSI middle @60, CSI heavy @30/60, MAE @60, plus biases, POD and FAR at 60 min."""
    lt, mt, ht = LMH[ds]; s = summarize(res)
    out = {"csiL30": cell(ds, res, "csi", L30, lt, ref), "csiL60": cell(ds, res, "csi", L60, lt, ref), "csiL120": cell(ds, res, "csi", L120, lt, ref),
           "csiM60": cell(ds, res, "csi", L60, mt, ref), "csiH30": cell(ds, res, "csi", L30, ht, ref), "csiH60": cell(ds, res, "csi", L60, ht, ref),
           "csiM30": cell(ds, res, "csi", L30, mt, ref), "csiM120": cell(ds, res, "csi", L120, mt, ref), "csiH120": cell(ds, res, "csi", L120, ht, ref),
           "mae60": cell(ds, res, "mae", L60, None, ref)}
    for tag, t in (("L", lt), ("M", mt), ("H", ht)):
        j = tidx(res, t)
        for l, ln in ((L30, 30), (L60, 60), (L120, 120)):
            out[f"bias{tag}{ln}"] = r3(s["bias"][l, j]); out[f"pod{tag}{ln}"] = r3(s["pod"][l, j]); out[f"far{tag}{ln}"] = r3(s["far"][l, j])
    out["csi_by_lead"] = {tag: [r3(x) for x in s["csi"][:, tidx(res, t)]] for tag, t in (("L", lt), ("M", mt), ("H", ht))}
    out["bias_by_lead"] = {tag: [r3(x) for x in s["bias"][:, tidx(res, t)]] for tag, t in (("L", lt), ("M", mt), ("H", ht))}
    out["mae_by_lead"] = [r3(x) for x in s["mae"]]
    W = weights(ds)[2]
    if len(res["counts"]) == W.shape[1]:
        for tag, t in (("L", lt), ("M", mt), ("H", ht)):
            b = np.stack([stat(res, "csi", l, t, W) for l in range(12)], 1); lo, hi = ci(b); out.setdefault("csi_lo_by_lead", {})[tag] = [r3(x) for x in lo]; out.setdefault("csi_hi_by_lead", {})[tag] = [r3(x) for x in hi]
            m = b.mean(1); lo, hi = ci(m); e = dict(v=r3(s["csi"][:, tidx(res, t)].mean()), lo=r3(lo), hi=r3(hi))
            if ref is not None and ref is not res:
                d = m - np.stack([stat(ref, "csi", l, t, W) for l in range(12)], 1).mean(1); dlo, dhi = ci(d); e.update(d=r3(e["v"] - summarize(ref)["csi"][:, tidx(ref, t)].mean()), dlo=r3(dlo), dhi=r3(dhi), sig=bool(dlo > 0 or dhi < 0))
            out[f"csi{tag}mean"] = e
    return out


def exists(ds, name):
    return (ROOT / "results" / ds / "score" / f"{name}.npz").exists()


NETS = [("convlstm", "ConvLSTM"), ("predrnn", "PredRNN"), ("simvp", "SimVP"), ("rainnet", "RainNet"), ("smaat_unet", "SmaAt-UNet"), ("exprecast", "exPreCast"), ("exprecast_native", "exPreCast, native"), ("unet", "U-Net")]
CELLS9 = [(f"csi{tag}{ln}", l, i) for i, tag in enumerate("LMH") for l, ln in ((2, 30), (5, 60), (11, 120))]   # (name, lead index, index into LMH[ds])
SIX = ("csiL30", "csiL60", "csiL120", "csiM60", "csiH30", "csiH60")                                              # the CSI columns of the main tables


# ============================================================================= 1b. network baselines after quantile mapping on the validation set
def qm_baselines(ds):
    """Every network baseline with its output quantile-mapped on the validation set (analysis/baseline_qm.py): scores, paired differences to both
    RainCatcher variants and to its own raw output, and a census of the comparisons (d = baseline minus RainCatcher)."""
    ref, b1 = ours(ds), load(ds, "@comp_b1"); out = dict(rows={}, census={})
    for key, lab in NETS:
        if not (OUT / f"{ds}__qm_{key}.npz").exists(): continue
        r, raw = load(ds, f"@qm_{key}"), load(ds, key); assert np.array_equal(r["start"], ref["start"]) and np.array_equal(raw["start"], ref["start"])
        e = dict(label=lab, **row(ds, r, ref))
        for name, l, i in CELLS9:
            t = LMH[ds][i]; x = paired(r, b1, "csi", l, t, ds); e[name].update(d_b1=r3(x[0]), sig_b1=x[3])
            x = paired(r, raw, "csi", l, t, ds); e[name].update(raw=r3(stat(raw, "csi", l, t)), gain=r3(x[0]), gain_sig=x[3])
        x = paired(r, b1, "mae", L60, None, ds); e["mae60"].update(d_b1=r3(x[0]), sig_b1=x[3]); out["rows"][key] = e
    for nm, cs in (("six", SIX), ("nine", [c[0] for c in CELLS9])):
        for refn, dk, sk in (("opt", "d", "sig"), ("b1", "d_b1", "sig_b1")):
            v = [(k, c, e[c][dk], e[c][sk]) for k, e in out["rows"].items() for c in cs]
            out["census"][f"{nm}_{refn}"] = dict(n=len(v), ours_better=sum(1 for _, _, d, s in v if s and d < 0), tie=[[k, c, r3(d)] for k, c, d, s in v if not s], ours_worse=[[k, c, r3(d)] for k, c, d, s in v if s and d > 0])
    return out


# ============================================================================= 1b'. network baselines thresholded per event at their own validation level
def _sweep_cuts(ds, key):
    """For one network baseline: the per-day test histograms and, for every event of LMH and lead time, the cut-offs of its raw output that give unit
    frequency bias and the highest CSI on the validation set (searched above the canonical floor, as for the regression head in op_analysis)."""
    z = sweep(ds); RW = float(z["RW"]); te, ho = z[f"te_{key}"], z[f"ho_{key}"]; lo_e = int(round(S_FLOOR[ds] / RW)) + 1; cuts = {}
    for k in range(len(LMH[ds])):
        for l in range(12):
            Hh, Fh, nh = roc_from_r(ho[l], k); csih, biash, _, _ = scores(Hh, Fh, nh)
            cuts[k, l] = (int(np.abs(biash[lo_e:] - 1).argmin() + lo_e), int(csih[lo_e:].argmax() + lo_e))
    return te, cuts, RW


@functools.lru_cache(maxsize=None)
def sweep(ds):
    z = dict(np.load(OUT / f"{ds}__sweep.npz")); assert np.array_equal(z["days"], weights(ds)[0]) and np.array_equal(z["start"], ours(ds)["start"]); return z


def sweep_day_counts(ds, key, cells):
    """per-day [hits, misses, false alarms] (D, n_cells, 3) of the baseline at its validation unit-bias cut and at its validation CSI-optimal cut."""
    te, cuts, _ = _sweep_cuts(ds, key); out = []
    for which in (0, 1):
        c = []
        for l, t in cells:
            k = LMH[ds].index(t); Hd, Fd, nd = roc_from_r(te[:, l], k); e = cuts[k, l][which]; c.append(np.stack([Hd[:, e], nd - Hd[:, e], Fd[:, e]], 1))
        out.append(np.stack(c, 1))
    return out


def sweep_baselines(ds):
    """Every network baseline with its raw output thresholded, per event and lead time, at the cut-off that gives unit bias (b1) or the highest CSI (opt) on
    the validation set: test-year CSI and bias, paired differences to the RainCatcher variant decoded for the same objective (unit bias: comp_b1; CSI-optimal:
    comp on the reported 0.05 grid and comp_fine on the 0.001 grid), and the best CSI that any cut-off attains on the test year (oracle, an upper bound)."""
    if not (OUT / f"{ds}__sweep.npz").exists(): return None
    z = sweep(ds); _, Wd, _ = weights(ds); ref = ours(ds); inv = np.unique(ref["day"], return_inverse=True)[1]; D = len(z["days"]); out = dict(rows={}, census={}, n_hold=int(z["n_hold"]))
    cells = [(l, LMH[ds][i]) for _, l, i in CELLS9]
    oc = {v: _day_counts(load(ds, "@" + v), cells, inv, D) for v in ("comp_b1", "comp", "comp_fine")}             # (D, 9, 3) [hits, misses, false alarms]
    csi_of = lambda c: c[..., 0] / np.maximum(c.sum(-1), 1)
    for key, lab in NETS:
        te, cuts, RW = _sweep_cuts(ds, key); e = dict(label=lab, by_lead={})
        for j, (name, l, i) in enumerate(CELLS9):
            Hd, Fd, nd = roc_from_r(te[:, l], i); assert np.array_equal(nd, oc["comp"][:, j, 0] + oc["comp"][:, j, 1]), (ds, key, name)   # same observed events per day
            H, F, n = Hd.sum(0), Fd.sum(0), nd.sum(); csi, bias, _, _ = scores(H, F, n); lo_e = int(round(S_FLOOR[ds] / RW)) + 1; c = {}
            for op, cut, refs in (("b1", cuts[i, l][0], ("comp_b1",)), ("opt", cuts[i, l][1], ("comp", "comp_fine"))):
                bc = np.stack([Hd[:, cut], nd - Hd[:, cut], Fd[:, cut]], 1); sb = csi_of(Wd @ bc); lo, hi = ci(sb); c[op] = dict(cut=r3(cut * RW), csi=r3(csi[cut]), lo=r3(lo), hi=r3(hi), bias=r3(bias[cut]))
                for rn in refs:
                    d = sb - csi_of(Wd @ oc[rn][:, j]); dlo, dhi = ci(d); c[op][f"d_{rn}"] = r3(csi[cut] - csi_of(oc[rn][:, j].sum(0))); c[op][f"lo_{rn}"], c[op][f"hi_{rn}"] = r3(dlo), r3(dhi); c[op][f"sig_{rn}"] = bool(dlo > 0 or dhi < 0)
            eo = int(csi[lo_e:].argmax() + lo_e); c["oracle"] = dict(cut=r3(eo * RW), csi=r3(csi[eo]), bias=r3(bias[eo])); e[name] = c
        for i, tag in enumerate("LMH"):
            cb, bb, co, bo = [], [], [], []
            for l in range(12):
                Hd, Fd, nd = roc_from_r(te[:, l], i); csi, bias, _, _ = scores(Hd.sum(0), Fd.sum(0), nd.sum()); a, b = cuts[i, l]; cb.append(r3(csi[a])); bb.append(r3(bias[a])); co.append(r3(csi[b])); bo.append(r3(bias[b]))
            e["by_lead"][tag] = dict(csi_b1=cb, bias_b1=bb, csi_opt=co, bias_opt=bo)
        out["rows"][key] = e
    for nm, cs in (("six", SIX), ("nine", [c[0] for c in CELLS9])):
        for op, rn in (("b1", "comp_b1"), ("opt", "comp"), ("opt", "comp_fine")):
            v = [(k, c, e[c][op][f"d_{rn}"], e[c][op][f"sig_{rn}"]) for k, e in out["rows"].items() for c in cs]
            out["census"][f"{nm}_{op}_{rn}"] = dict(n=len(v), ours_better=sum(1 for _, _, d, s in v if s and d < 0), tie=[[k, c, r3(d)] for k, c, d, s in v if not s], ours_worse=[[k, c, r3(d)] for k, c, d, s in v if s and d > 0])
    return out


# ============================================================================= 1c. multiplicity: Holm-corrected bootstrap tests with many resamples
N_BOOT_P = 100000


def _day_counts(res, cells, inv, D):
    c = np.stack([res["counts"][:, l, tidx(res, t)] for l, t in cells], 1).astype(np.float64); out = np.zeros((D,) + c.shape[1:]); np.add.at(out, inv, c); return out


def _boot_p(da, db, seed=1):
    """two-sided day-block bootstrap p-values of CSI(a) - CSI(b), one per cell, from N_BOOT_P resamples (same resampled days for a and b)."""
    csi = lambda c: c[..., 0] / np.maximum(c.sum(-1), 1); D = da.shape[0]; rng = np.random.default_rng(seed); le = np.zeros(da.shape[1]); ge_ = np.zeros(da.shape[1]); done = 0
    while done < N_BOOT_P:
        n = min(5000, N_BOOT_P - done); idx = rng.integers(0, D, size=(n, D)); w = np.zeros((n, D)); np.add.at(w, (np.arange(n)[:, None], idx), 1.0)
        d = csi(np.tensordot(w, da, 1)) - csi(np.tensordot(w, db, 1)); le += (d <= 0).sum(0); ge_ += (d >= 0).sum(0); done += n
    return np.minimum(1.0, 2 * (np.minimum(le, ge_) + 1) / (N_BOOT_P + 1))


def _holm(p, alpha=0.05):
    p = np.asarray(p); rej = np.zeros(len(p), bool)
    for i, j in enumerate(np.argsort(p, kind="stable")):
        if p[j] <= alpha / (len(p) - i): rej[j] = True
        else: break
    return rej


def multiplicity():
    """Families: RainCatcher (CSI-optimal) against the 14 baselines; RainCatcher (unit bias and CSI-optimal) against the 8 quantile-mapped network baselines.
    Each family is tested over the six table cells and over all nine cells per dataset, pooled over the three datasets."""
    fam = {k: dict(six=[], nine=[]) for k in ("base", "base_b1", "qm_b1", "qm_opt", "sw_b1", "sw_opt")}
    for ds in DATASETS:
        ref, b1 = ours(ds), load(ds, "@comp_b1"); u, inv = np.unique(ref["day"], return_inverse=True); D = len(u); cells = [(l, LMH[ds][i]) for _, l, i in CELLS9]
        da, db1 = _day_counts(ref, cells, inv, D), _day_counts(b1, cells, inv, D); csi = lambda c: c[..., 0] / np.maximum(c.sum(-1), 1)
        def add(name, a, key, lab, dbb=None):
            if dbb is None: rb = load(ds, key); assert np.array_equal(rb["start"], ref["start"]); dbb = _day_counts(rb, cells, inv, D)
            p = _boot_p(a, dbb); d = csi(a.sum(0)) - csi(dbb.sum(0))
            for j, (cn, _, _) in enumerate(CELLS9):
                rec = [ds, lab, cn, r3(d[j]), float(p[j])]; fam[name]["nine"].append(rec)
                if cn in SIX: fam[name]["six"].append(rec)
        for key, _ in PLAIN: add("base", da, key, key); add("base_b1", db1, key, key)
        if (OUT / f"{ds}__sweep.npz").exists():      # network baselines thresholded per event at their own validation unit-bias / CSI-optimal level
            for key, _ in NETS:
                cb1, copt = sweep_day_counts(ds, key, cells); add("sw_b1", db1, None, key, cb1); add("sw_opt", da, None, key, copt)
        for key, _ in NETS:
            if (OUT / f"{ds}__qm_{key}.npz").exists(): add("qm_b1", db1, f"@qm_{key}", key); add("qm_opt", da, f"@qm_{key}", key)
    out = dict(n_boot=N_BOOT_P)
    for name, f in fam.items():
        out[name] = {}
        for nm, recs in f.items():
            if not recs: continue
            p = np.array([r[4] for r in recs]); d = np.array([r[3] for r in recs]); rej = _holm(p)
            out[name][nm] = dict(n=len(recs), raw_sig=int((p < 0.05).sum()), holm_sig=int(rej.sum()), holm_ours_better=int((rej & (d > 0)).sum()), holm_ours_worse=[r[:4] + [round(r[4], 5)] for r, x in zip(recs, rej) if x and r[3] < 0],
                                 not_sig=[r[:4] + [round(r[4], 5)] for r, x in zip(recs, rej) if not x], min_p=float(p.min()))
    return out


# ============================================================================= 1. main comparison, equal treatment, decodings
def main_tables(ds):
    ref = ours(ds); out = dict(ours=row(ds, ref), n_seq=int(len(ref["counts"])), n_days=int(len(np.unique(ref["day"]))), plain={}, full={}, decode={})
    for key, lab in PLAIN:
        if exists(ds, key): out["plain"][key] = dict(label=lab, **row(ds, load(ds, key), ref))
    for key, lab in FULL:
        if exists(ds, key): out["full"][key] = dict(label=lab, **row(ds, load(ds, key), ref))
    for key, lab in DECODE:
        out["decode"][key[1:]] = dict(label=lab, **row(ds, load(ds, key), ref))
    # named paired comparisons between decodings (a - b)
    pairs = [("comp", "reg_qm_tta"), ("comp_b1", "reg_qm_tta"), ("comp", "comp_b1"), ("reg_qm_tta", "reg_tta"), ("plain_qm", "plain"), ("reg_tta", "reg"), ("reg", "plain"),
             ("comp", "comp_notta"), ("comp_fine", "comp"), ("comp_p50", "reg_tta"), ("comp_b1", "plain"), ("comp", "plain"), ("reg_qm_tta", "plain_qm"), ("comp", "comp_noqm")]
    lt, mt, ht = LMH[ds]; out["pairs"] = {}
    for a, b in pairs:
        ra, rb = load(ds, "@" + a), load(ds, "@" + b); d = {}
        for tag, t in (("L", lt), ("M", mt), ("H", ht)):
            for l, ln in ((L30, 30), (L60, 60), (L120, 120)):
                x = paired(ra, rb, "csi", l, t, ds); d[f"csi{tag}{ln}"] = dict(d=r3(x[0]), lo=r3(x[1]), hi=r3(x[2]), sig=x[3])
        x = paired(ra, rb, "mae", L60, None, ds); d["mae60"] = dict(d=r3(x[0]), lo=r3(x[1]), hi=r3(x[2]), sig=x[3]); out["pairs"][f"{a}-{b}"] = d
    # equal treatment
    out["equal"] = {}
    for pk, fk, lab in BACKBONES:
        fr = ref if fk is None else (load(ds, fk) if exists(ds, fk) else None); pr = load(ds, pk) if exists(ds, pk) else None
        if fr is None or pr is None: continue
        e = dict(label=lab)
        for tag, t in (("L", lt), ("M", mt), ("H", ht)):
            for l, ln in ((L30, 30), (L60, 60), (L120, 120)):
                e[f"plain_{tag}{ln}"] = r3(stat(pr, "csi", l, t)); e[f"full_{tag}{ln}"] = r3(stat(fr, "csi", l, t))
                if fk is not None: x = paired(fr, ref, "csi", l, t, ds); e[f"gap_{tag}{ln}"] = dict(d=r3(x[0]), lo=r3(x[1]), hi=r3(x[2]), sig=x[3])
        e["plain_mae60"] = r3(stat(pr, "mae", L60)); e["full_mae60"] = r3(stat(fr, "mae", L60)); out["equal"][pk] = e
    # significance census: plain-recipe / classical methods vs ours, all table cells
    cells = ("csiL30", "csiL60", "csiL120", "csiM60", "csiH30", "csiH60"); ns = [(k, c) for k, v in out["plain"].items() for c in cells if not v[c]["sig"]]
    worse = [(k, c) for k, v in {**out["plain"], **out["full"]}.items() for c in cells if v[c]["d"] > 0 and v[c]["sig"]]
    out["not_significant_vs_ours"] = ns; out["significantly_better_than_ours"] = worse
    return out


# ============================================================================= 2. scores at all thresholds, FSS, probabilistic
def thresholds_fss_prob(ds):
    ref = ours(ds); out = dict(thr=[float(t) for t in ref["thr"]], scales=[int(s) for s in ref["scales"]], csi60={}, bias60={}, fss60={}, prob={})
    names = [("ours", OURS[ds] + "__cls_qm_tta"), ("ours_b1", "@comp_b1"), ("reg_qm_tta", "@reg_qm_tta"), ("unet", "unet"), ("unet_qm", "@plain_qm"), ("linda", "linda"), ("sprog", "sprog"), ("steps", "steps"), ("anvil", "anvil"), ("lk", "lk"),
             ("persistence", "persistence")]
    for lab, key in names:
        res = load(ds, key); s = summarize(res)
        out["csi60"][lab] = [r3(x) for x in s["csi"][L60]]; out["bias60"][lab] = [r3(x) for x in s["bias"][L60]]; out["fss60"][lab] = [[r3(x) for x in r] for r in s["fss"][L60]]   # (T, S)
    # probabilistic: ours (TTA mean of classifier probabilities) vs STEPS member fractions
    for lab, key in (("ours", OURS[ds] + "__cls_qm_tta"), ("steps", "steps")):
        res = load(ds, key); s = summarize(res); a = auc(res); W = weights(ds)[2]
        tot = res["counts"].sum(0); npx = res["n_px"].sum(0); d = dict(prob_thr=[float(t) for t in res["prob_thr"]])
        base = np.array([(tot[:, tidx(res, t), 0] + tot[:, tidx(res, t), 1]) / npx for t in res["prob_thr"]])   # (Tp, L) climatological frequency on the test set
        bss = 1 - s["brier"] / (base * (1 - base))
        bb = bootstrap(res, W, "brier"); lo, hi = ci(bb)
        d.update(brier=[[r3(x) for x in r] for r in s["brier"]], bss=[[r3(x) for x in r] for r in bss], auc=[[r3(x) for x in r] for r in a], base=[[r3(x) for x in r] for r in base],
                 brier_lo=[[r3(x) for x in r] for r in lo], brier_hi=[[r3(x) for x in r] for r in hi])
        cen, ffreq, ofreq = reliability(res); d.update(rel_centre=[r3(x) for x in cen], rel_ffreq=[[[r3(x) for x in r] for r in q] for q in ffreq[:, [L30, L60, L120]]],
                                                      rel_ofreq=[[[r3(x) for x in r] for r in q] for q in ofreq[:, [L30, L60, L120]]])
        # the best CSI attainable by thresholding this probability on the 0.05 grid, chosen ON THE TEST SET (an upper bound for the method)
        H = res["roc"][..., 0]; F = res["roc"][..., 1]; n = np.array([tot[:, tidx(res, t), 0] + tot[:, tidx(res, t), 1] for t in res["prob_thr"]])
        csi = H / np.maximum(n[..., None] + F, 1); d["oracle_csi"] = [[r3(x) for x in r] for r in csi.max(-1)]; d["oracle_p"] = [[r3(PGRID[i]) for i in r] for r in csi.argmax(-1)]
        out["prob"][lab] = d
    bo, bs = load(ds, OURS[ds] + "__cls_qm_tta"), load(ds, "steps"); W = weights(ds)[2]
    # ---- exact evaluation over every threshold of each probability (review round). The stored scores use the grid 0.05, ..., 0.95, and the scorer received the
    # STEPS member fraction in half precision, so that nine of its twenty levels fell below their grid value (see analysis/steps_prob.py). Here the ROC area, the
    # best CSI over thresholds and the reliability table come from the 0.001 histogram of the exceedance head and from the member counts of the STEPS rerun.
    h = hist(ds); NP = int(h["NP"]); Kp = len(bs["prob_thr"]); tp = h["te_pT"].sum(0).astype(np.float64)
    out["prob"]["ours"].update(exact=True, **prob_exact(tp[:Kp], (np.arange(NP) + 0.5) / NP, 1.0 / NP, np.minimum(np.arange(NP) * 10 // NP, 9), np.minimum(np.arange(NP) * 20 // NP, 19), keep_brier=False))
    f = OUT / f"{ds}__steps_prob.npz"; out["prob"]["steps"]["exact"] = bool(f.exists())
    if f.exists():
        z = np.load(f); assert np.array_equal(z["start"], bs["start"]) and bool(z["done"].all()) and int(z["n_members"]) == 20; hs = z["h"].astype(np.float64); q = np.arange(21) / 20
        ref_counts = bs["counts"][:, :, [tidx(bs, t) for t in z["thr_score"]]]; assert np.array_equal(ref_counts, z["mean_counts"]), "the rerun does not reproduce the stored ensemble"
        bs = dict(bs); bs["brier"] = (hs[..., 0] * q ** 2 + hs[..., 1] * (1 - q) ** 2).sum(-1)      # (N, K, L) Brier sums with the exact member fractions
        out["prob"]["steps"].update(prob_exact(hs.sum(0), q, 1.0 / 20, np.minimum(np.arange(21) // 2, 9), np.arange(21), keep_brier=True))
        bb = bootstrap(bs, W, "brier"); lo, hi = ci(bb); out["prob"]["steps"].update(brier_lo=[[r3(x) for x in r] for r in lo], brier_hi=[[r3(x) for x in r] for r in hi])
    d = bootstrap(bo, W, "brier")[:, : len(bs["prob_thr"])] - bootstrap(bs, W, "brier"); lo, hi = ci(d)
    out["prob"]["brier_diff_sig"] = [[bool(h < 0 or l > 0) for l, h in zip(a, b)] for a, b in zip(lo, hi)]
    return out


def prob_exact(tot, values, step, g10, grel, keep_brier):
    """tot (K, L, NV, 2): counts of forecasts by probability level (values ascending) and outcome [no event, event]. Exact ROC area (Mann-Whitney, ties counted
    half), the best CSI over all thresholds 'level >= e * step' with e >= 1 (chosen on the test set) and its level, the reliability table in ten bins (mean forecast
    probability, observed frequency, share of the forecasts) at 30, 60 and 120 min, and the reliability and resolution terms of the Brier score relative to its
    uncertainty term (levels grouped by grel). With keep_brier also the Brier score and skill score computed from the levels."""
    neg, pos = tot[..., 0], tot[..., 1]; H, F = tail(pos), tail(neg); n = H[..., :1]; N = (neg + pos).sum(-1); base = pos.sum(-1) / N; unc = base * (1 - base)
    pod, pofd = H / np.maximum(n, 1), F / np.maximum(F[..., :1], 1); auc = -np.trapezoid(pod, pofd, axis=-1)
    csi = H / np.maximum(n + F, 1); e = csi[..., 1:].argmax(-1) + 1; best = np.take_along_axis(csi, e[..., None], -1)[..., 0]
    L2 = lambda a: [[r3(x) for x in r] for r in a]; out = dict(auc=L2(auc), oracle_csi=L2(best), oracle_p=L2(e * step), base=L2(base))
    if keep_brier: brier = (neg * values ** 2 + pos * (1 - values) ** 2).sum(-1) / N; out.update(brier=L2(brier), bss=L2(1 - brier / unc))
    def grp(g, w):       # sum of w over the levels of each group -> (K, L, n_groups)
        o = np.zeros(w.shape[:-1] + (int(g.max()) + 1,)); np.add.at(o, (slice(None), slice(None), g), w); return o
    ng, pg, fg = grp(grel, neg + pos), grp(grel, pos), grp(grel, (neg + pos) * values); ok = ng > 0; fo = np.where(ok, fg / np.maximum(ng, 1), 0.0); ob = np.where(ok, pg / np.maximum(ng, 1), 0.0)
    out.update(rel_unc=L2((ng * (fo - ob) ** 2).sum(-1) / N / unc), res_unc=L2((ng * (ob - base[..., None]) ** 2).sum(-1) / N / unc))
    n10, p10, f10 = grp(g10, neg + pos), grp(g10, pos), grp(g10, (neg + pos) * values); sel = [L30, L60, L120]
    out["rel10"] = dict(x=[[[r3(v) if c > 0 else None for v, c in zip(a, b)] for a, b in zip(f10[k, sel] / np.maximum(n10[k, sel], 1), n10[k, sel])] for k in range(len(tot))],
                        o=[[[r3(v) if c > 0 else None for v, c in zip(a, b)] for a, b in zip(p10[k, sel] / np.maximum(n10[k, sel], 1), n10[k, sel])] for k in range(len(tot))],
                        share=[[[r3(v) for v in a] for a in n10[k, sel] / N[k, sel, None]] for k in range(len(tot))], leads=[30, 60, 120])
    return out


# ============================================================================= 3. operating points from the per-day histograms
def root_G(n, p):
    """Root in (0, 1] of G(c) = sum n (p - c (1 - p))_+ - c sum n p (Proposition 1), for a histogram n of probabilities p."""
    pi = (n * p).sum(); lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if (n * np.maximum(p - mid * (1 - p), 0)).sum() - mid * pi > 0: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)


def prop2_levels(h, tau, RW, vmax, nmin=2000):
    """Plug-in evaluation of Proposition 2. h (NPB, NR): test-year counts by exceedance-probability bin (the conditioning information) and observed-value bin.
    For each probability bin the sign of the left derivative of the conditional risk at tau decides whether the risk minimizer reaches tau; the level is the
    lower edge of the lowest bin from which every populated bin says yes (None if there is none). Variants of the loss: the training loss ('full'),
    the same without the intensity weight, the absolute error, the squared error."""
    NPB, NR = h.shape; et = int(round(tau / RW)); y = (np.arange(NR) + 0.5) * RW / vmax; u = np.abs(y - tau / vmax); hh = h.astype(np.float64); n = hh.sum(1); out = {}
    for name, w, psi in (("full", 1 + 4 * y, 2 * u + 0.5), ("noweight", np.ones(NR), 2 * u + 0.5), ("l1", np.ones(NR), np.ones(NR)), ("l2", np.ones(NR), 2 * u)):
        yes = (hh[:, et:] * (w * psi)[et:]).sum(1) >= (hh[:, :et] * (w * psi)[:et]).sum(1); b = NPB
        for i in range(NPB - 1, -1, -1):
            if n[i] < nmin: continue
            if yes[i]: b = i
            else: break
        out[name] = None if b == NPB else r3(b / NPB)
    return out


def op_analysis(ds):
    h = hist(ds); K = len(THR[ds]); NP, NR, RW = int(h["NP"]), int(h["NR"]), float(h["RW"]); CR = int(h["CR"])
    _, Wd, _ = weights(ds); assert np.array_equal(weights(ds)[0], h["days"])
    teP, teR, teRp, teRq = h["te_pT"], h["te_r"], h["te_rp"], h["te_rq"]; out = dict(thr=list(THR[ds]), lead_min=[int(x) for x in LEADS], cells={})
    lev = dict(np.load(OUT / f"{ds}__level.npz")) if (OUT / f"{ds}__level.npz").exists() else None
    agg = lambda a: a.sum(0)
    base = teP.sum(0).sum(-2); out["base_rate"] = [[r3(x) for x in r] for r in base[..., 1] / base.sum(-1)]

    def boot(Hd, Fd, nd):
        """per-day hits, false alarms, events at ONE operating point -> CSI and bias: value, CI, bootstrap samples."""
        Hb, Fb, nb = Wd @ Hd, Wd @ Fd, Wd @ nd; return Hb / np.maximum(nb + Fb, 1), (Hb + Fb) / np.maximum(nb, 1)

    for k, t in enumerate(THR[ds]):
        et = int(round(t / RW))
        for L in range(12):
            c = {}
            Hd, Fd, nd = roc_from_p(teP[:, k, L]); H, F, n = Hd.sum(0), Fd.sum(0), nd.sum(); csi, bias, pod, sr = scores(H, F, n)
            Hh, Fh, nh = roc_from_p(h["ho_pT"][k, L]); csih, biash, _, _ = scores(Hh, Fh, nh)
            e_star = int(round(float(h["pstar_saved"][k, L]) * NP)); e_b1 = int(round(float(h["p_b1"][k, L]) * NP)); e_fine = int(round(float(h["p_fine"][k, L]) * NP)); e_or = int(csi[1:].argmax() + 1)
            samples = {}
            for nm, e in (("cls_csi", e_star), ("cls_b1", e_b1), ("cls_p50", NP // 2), ("cls_fine", e_fine), ("cls_oracle", e_or)):
                cb, bb = boot(Hd[:, e], Fd[:, e], nd); samples[nm] = cb; lo, hi = ci(cb)
                c[nm] = dict(p=r3(e / NP), csi=r3(csi[e]), lo=r3(lo), hi=r3(hi), bias=r3(bias[e]), pod=r3(pod[e]), sr=r3(sr[e]))
            c["holdout"] = dict(csi_at_pstar=r3(csih[e_star]), csi_fine=r3(csih[e_fine]), theta_fine=r3(csih[e_fine] / (1 + csih[e_fine])), p_fine=r3(e_fine / NP),
                                theta_star=r3(csih[e_star] / (1 + csih[e_star])), bias_at_pstar=r3(biash[e_star]), bias_fine=r3(biash[e_fine]))
            c["theta_test"] = r3(csi[e_or] / (1 + csi[e_or]))
            # Proposition 1 out of sample: the closed-form level of the validation set against the threshold that is best in the test year, the CSI lost by
            # using it (and by the two fitted thresholds), and the score that the root of G predicts from the test-year forecast probabilities alone
            e_cf = max(int(round(c["holdout"]["theta_fine"] * NP)), 1); Cp = root_G(teP[:, k, L].sum(0).sum(-1).astype(np.float64), (np.arange(NP) + 0.5) / NP)
            c["law"] = dict(theta_ho=c["holdout"]["theta_fine"], p_test=r3(e_or / NP), csi_test=r3(csi[e_or]), loss_closed=r3(csi[e_or] - csi[e_cf]), loss_fine=r3(csi[e_or] - csi[e_fine]),
                            loss_coarse=r3(csi[e_or] - csi[e_star]), csi_pred=r3(Cp), theta_pred=r3(Cp / (1 + Cp)))
            if lev is not None: c["prop2"] = prop2_levels(lev["h"][k, L], t, float(lev["RW"]), float(lev["vmax"]))
            for nm, te, ho in (("reg", teR, h["ho_r"]), ("plain", teRp, h["ho_rp"])):
                Hd2, Fd2, nd2 = roc_from_r(te[:, L], k); H2, F2, n2 = Hd2.sum(0), Fd2.sum(0), nd2.sum(); csi2, bias2, pod2, sr2 = scores(H2, F2, n2)
                Hh2, Fh2, nh2 = roc_from_r(ho[L], k); csih2, biash2, _, _ = scores(Hh2, Fh2, nh2)
                lo_e = int(round(S_FLOOR[ds] / RW)) + 1   # cut-offs are searched above the canonical floor
                c_b1 = int(np.abs(biash2[lo_e:] - 1).argmin() + lo_e); c_csi = int(csih2[lo_e:].argmax() + lo_e)
                for op, e in (("native", et), ("b1", c_b1), ("csi", c_csi)):
                    cb, bb = boot(Hd2[:, e], Fd2[:, e], nd2); samples[f"{nm}_{op}"] = cb; lo, hi = ci(cb)
                    c[f"{nm}_{op}"] = dict(cut=r3(e * RW), csi=r3(csi2[e]), lo=r3(lo), hi=r3(hi), bias=r3(bias2[e]), pod=r3(pod2[e]), sr=r3(sr2[e]))
                if nm == "reg":
                    n_reg = H2[et] + F2[et]
                    if n_reg > 0:
                        e_eff = int(np.abs((H + F)[1:] - n_reg).argmin() + 1); c["p_eff"] = r3(e_eff / NP)
                        J = h["joint"][k, L].astype(np.float64); rc = et // CR; band = J[rc - 1: rc + 1].sum(0)
                        if band.sum() >= 1000:
                            cdf = np.cumsum(band) / band.sum(); c["contour_q"] = [r3((np.searchsorted(cdf, q) + 0.5) / len(band)) for q in (0.25, 0.5, 0.75)]; c["contour_n"] = int(band.sum())
                        pc = int(round(e_eff / NP * J.shape[1])); a = J[rc:, pc:].sum(); b = J[rc:, :].sum() + J[:, pc:].sum() - a; c["iou_matched"] = r3(a / max(b, 1))
                    c["reg_area_frac"] = r3(n_reg / max(n, 1))
            # QM regression (native cut at tau on the quantile-mapped field)
            Hd3, Fd3, nd3 = roc_from_r(teRq[:, L], k); cb, bb = boot(Hd3[:, et], Fd3[:, et], nd3); samples["regqm"] = cb
            h3, f3, n3 = Hd3[:, et].sum(), Fd3[:, et].sum(), nd3.sum()
            c["regqm"] = dict(csi=r3(h3 / max(n3 + f3, 1)), bias=r3((h3 + f3) / max(n3, 1)), pod=r3(h3 / max(n3, 1)), sr=r3(h3 / max(h3 + f3, 1)))
            c["diff"] = {}
            for a, b in (("cls_csi", "reg_csi"), ("cls_b1", "reg_b1"), ("cls_csi", "cls_b1"), ("reg_csi", "plain_csi"), ("reg_b1", "plain_b1"), ("cls_p50", "reg_native"), ("cls_csi", "cls_oracle"), ("cls_fine", "cls_csi"), ("reg_b1", "reg_native"), ("plain_b1", "plain_native")):
                d = samples[a] - samples[b]; lo, hi = ci(d); c["diff"][f"{a}-{b}"] = dict(d=r3(c[a]["csi"] - c[b]["csi"]), lo=r3(lo), hi=r3(hi), sig=bool(lo > 0 or hi < 0))
            out["cells"][f"{k}_{L}"] = c
    # performance curves at 60 min (aggregate): POD and success ratio along each ranking statistic, sampled for the figures
    out["curves"] = {}
    for k, t in enumerate(THR[ds]):
        for L in (L30, L60, L120):
            d = {}
            H, F, n = roc_from_p(agg(teP)[k, L]); csi, bias, pod, sr = scores(H, F, n); e = np.unique(np.r_[np.arange(1, 50), np.arange(50, NP, 5)])
            d["cls"] = dict(p=[r3(x / NP) for x in e], pod=[r3(x) for x in pod[e]], sr=[r3(x) for x in sr[e]], csi=[r3(x) for x in csi[e]], bias=[r3(x) for x in bias[e]])
            for nm, te in (("reg", teR), ("plain", teRp)):
                H2, F2, n2 = roc_from_r(agg(te)[L], k); csi2, bias2, pod2, sr2 = scores(H2, F2, n2); lo_e = int(round(S_FLOOR[ds] / RW)) + 1; e2 = np.arange(lo_e, NR, 2)
                e2 = e2[(H2[e2] + F2[e2]) > 0.002 * n2]
                d[nm] = dict(cut=[r3(x * RW) for x in e2], pod=[r3(x) for x in pod2[e2]], sr=[r3(x) for x in sr2[e2]], csi=[r3(x) for x in csi2[e2]], bias=[r3(x) for x in bias2[e2]])
            out["curves"][f"{k}_{L}"] = d
    return out


S_FLOOR = dict(nhabe=10.0, sevir=0.0, taasrad=10.0)


# ============================================================================= 4. spectra and marginal distributions
def spectra(ds):
    h = hist(ds); names = [str(n) for n in h["marg_names"]]; psd = h["psd"]; NK = psd.shape[-1]; n = min(hist(ds)["mask"].shape) // 2; km = dict(nhabe=0.9, sevir=1.0, taasrad=1.0)[ds]
    size = hist(ds)["mask"].shape[0]; k = np.arange(NK); wl = np.where(k > 0, size * km / np.maximum(k, 1), np.inf)
    out = dict(names=names, leads=[int(10 * (l + 1)) for l in h["psd_leads"]], wavelength_km=[r3(x) for x in wl[1:n + 1]], psd={nm: [[float(x) for x in psd[i, li, 1:n + 1]] for li in range(psd.shape[1])] for i, nm in enumerate(names)})
    # share of the observed variance retained at wavelengths below 16 km and below 8 km
    out["ratio"] = {}
    for i, nm in enumerate(names):
        out["ratio"][nm] = {}
        for li, l in enumerate(out["leads"]):
            for lim in (8, 16, 32):
                sel = (wl[1:n + 1] <= lim); out["ratio"][nm][f"{l}min_le{lim}km"] = r3(psd[i, li, 1:n + 1][sel].sum() / max(psd[0, li, 1:n + 1][sel].sum(), 1e-9))
            sel = (wl[1:n + 1] >= 64); out["ratio"][nm][f"{l}min_ge64km"] = r3(psd[i, li, 1:n + 1][sel].sum() / max(psd[0, li, 1:n + 1][sel].sum(), 1e-9))
    RW = float(h["RW"]); m = h["marg"].astype(np.float64); out["marg_edges"] = [r3(x) for x in np.arange(m.shape[-1] + 1) * RW]
    out["marg"] = {nm: [[float(x) for x in m[i, l]] for l in (L30, L60, L120)] for i, nm in enumerate(names)}
    # area fraction at or above each classifier threshold at 60 min, forecast / observed
    out["area_ratio60"] = {nm: [r3(m[i, L60, int(round(t / RW)):].sum() / max(m[0, L60, int(round(t / RW)):].sum(), 1)) for t in THR[ds]] for i, nm in enumerate(names)}
    return out


# ============================================================================= 5. stratified scores
def strata(ds):
    ref = ours(ds); lt, mt, ht = LMH[ds]; h = hist(ds); out = {}
    methods = [("ours", OURS[ds] + "__cls_qm_tta"), ("ours_b1", "@comp_b1"), ("unet", "unet"), ("sprog", "sprog"), ("linda", "linda"), ("persistence", "persistence")]
    res = {lab: load(ds, key) for lab, key in methods}
    for r in res.values(): assert np.array_equal(r["start"], ref["start"])
    _, _, W = weights(ds)

    def group(sel, label):
        d = dict(n=int(sel.sum()), n_days=int(len(np.unique(ref["day"][sel]))))
        for lab, r in res.items():
            c = r["counts"][sel].sum(0); wb = W[:, sel]
            for tag, t in (("L", lt), ("M", mt), ("H", ht)):
                j = tidx(r, t); x = c[L60, j]; d[f"{lab}_{tag}"] = r3(x[0] / max(x.sum(), 1)); d[f"{lab}_{tag}_bias"] = r3((x[0] + x[2]) / max(x[0] + x[1], 1))
                cb = np.tensordot(wb, r["counts"][sel][:, L60, j], 1); s = cb[:, 0] / np.maximum(cb.sum(-1), 1); lo, hi = ci(s); d[f"{lab}_{tag}_lo"], d[f"{lab}_{tag}_hi"] = r3(lo), r3(hi)
        out[label] = d

    # area tendency of the lowest threshold between the last input frame and +60 min
    fr = h["frac"]; a0, a60 = fr[:, 0, 0], fr[:, 6, 0]; wet = np.maximum(a0, a60) >= 0.01; ratio = (a60 + 1e-6) / (a0 + 1e-6)
    out["tendency_def"] = "area at or above the lowest threshold at +60 min divided by that of the last input frame; sequences with at least 1 % wet area in either"
    group(wet & (ratio < 0.8), "decay"); group(wet & (ratio >= 0.8) & (ratio <= 1.25), "steady"); group(wet & (ratio > 1.25), "growth"); group(~wet, "dry")
    # onset: (almost) no rain in the last input frame, rain at +60 min (a subset of the growing windows)
    group((a0 < 0.01) & (a60 >= 0.01), "onset"); out["onset_def"] = "less than 1 % of the scored area at or above the lowest threshold in the last input frame and at least 1 % at +60 min"
    out["n_wet"] = int(wet.sum())
    if ds == "nhabe":
        t_issue = pd.to_datetime(ref["t0"], unit="s", origin="2000-01-01") + pd.Timedelta(minutes=30) + pd.Timedelta(hours=7)   # local time of the last input frame
        hr = np.asarray(t_issue.hour); mo = np.asarray(t_issue.month)
        for a, b in ((13, 15), (15, 17), (17, 19), (19, 22)): group((hr >= a) & (hr < b), f"hour_{a}-{b}")
        for a, lab in (((5, 6), "May-Jun"), ((7, 8), "Jul-Aug"), ((9, 10), "Sep-Oct"), ((11, 12), "Nov-Dec")): group(np.isin(mo, a), f"month_{lab}")
        out["hours_present"] = sorted(int(x) for x in np.unique(hr)); out["months_present"] = sorted(int(x) for x in np.unique(mo))
    # range dependence (single-radar datasets): CSI at 60 min in rings around the grid centre
    if ds in ("nhabe", "taasrad"):
        cm = h["cmap"]; names = [str(n) for n in h["cmap_names"]]; mask = h["mask"]; H_, W_ = mask.shape; km = dict(nhabe=0.9, taasrad=1.0)[ds]
        yy, xx = np.mgrid[:H_, :W_]; rr = np.hypot(yy - (H_ - 1) / 2, xx - (W_ - 1) / 2) * km; edges = [0, 30, 60, 90, 120, 150] if ds == "nhabe" else [0, 30, 60, 90, 120]
        out["range"] = dict(edges_km=edges, names=names, leads=[int(10 * (l + 1)) for l in h["psd_leads"]], csi={})
        for i, nm in enumerate(names):
            out["range"]["csi"][nm] = [[[r3(cm[i, li, k, 0][(rr >= a) & (rr < b) & mask].sum() / max(cm[i, li, k][:, (rr >= a) & (rr < b) & mask].sum(), 1)) for a, b in zip(edges[:-1], edges[1:])]
                                        for k in range(len(THR[ds]))] for li in range(cm.shape[1])]
    return out


# ============================================================================= 6. seeds, leave-one-year-out, gauges, cost, ablations
def seeds(ds):
    out = {}
    for s, suf in ((0, ""), (1, "_s1"), (2, "_s2")):
        key = f"{OURS[ds]}{suf}__cls_qm_tta"
        if exists(ds, key): out[str(s)] = {k: v["v"] for k, v in row(ds, load(ds, key)).items() if isinstance(v, dict) and "v" in v}
    if ds == "nhabe":
        out["rainnet_full"] = {}
        for s, suf in ((0, ""), (1, "_s1"), (2, "_s2")):
            key = f"rainnet_full{suf}__cls_qm_tta"
            if exists(ds, key): out["rainnet_full"][str(s)] = {k: v["v"] for k, v in row(ds, load(ds, key)).items() if isinstance(v, dict) and "v" in v}
    return out


def loyo():
    out = {}
    folds = {"2023": (OURS["nhabe"] + "__cls_qm_tta", "unet", "sprog", "persistence"), "2022": ("loyo22_cls__cls_qm_tta", "loyo22_r1", "sprog_loyo22", "persistence_loyo22"),
             "2021": ("loyo21_cls__cls_qm_tta", "loyo21_r1", "sprog_loyo21", "persistence_loyo21"), "2020": ("loyo20_cls__cls_qm_tta", "loyo20_r1", "sprog_loyo20", "persistence_loyo20")}
    for yr, (a, b, c, d) in folds.items():
        ra, rb, rc = load("nhabe", a), load("nhabe", b), load("nhabe", c); u, inv, w = day_draws(ra["day"]); W = w[:, inv]; o = dict(n_seq=int(len(ra["counts"])), n_days=int(len(u)))
        js = json.load(open(ROOT / "results/nhabe/score" / f"{a}.json")); o["train_years"], o["hold_year"] = js.get("train_years"), js.get("hold_year")
        for tag, t, leads in (("L", 20.0, (L30, L60, L120)), ("M", 30.0, (L60,)), ("H", 40.0, (L30, L60))):
            for l in leads:
                ln = 10 * (l + 1); va, vb, vc = stat(ra, "csi", l, t), stat(rb, "csi", l, t), stat(rc, "csi", l, t)
                dd = stat(ra, "csi", l, t, W) - stat(rb, "csi", l, t, W); lo, hi = ci(dd); la, ha = ci(stat(ra, "csi", l, t, W))
                o[f"csi{tag}{ln}"] = dict(ours=r3(va), lo=r3(la), hi=r3(ha), unet=r3(vb), sprog=r3(vc), d=r3(va - vb), dlo=r3(lo), dhi=r3(hi), sig=bool(lo > 0 or hi < 0))
        o["mae60"] = dict(ours=r3(stat(ra, "mae", L60)), unet=r3(stat(rb, "mae", L60)), sprog=r3(stat(rc, "mae", L60)))
        s = summarize(ra); o["biasH60"] = r3(s["bias"][L60, tidx(ra, 40.0)]); o["biasL60"] = r3(s["bias"][L60, tidx(ra, 20.0)])
        pf = ROOT / "results/nhabe/score" / f"{a}_pstar.npy"
        if pf.exists(): o["pstar60"] = [r3(x) for x in np.load(pf)[:, L60]]
        out[yr] = o
    return out


def gauges():
    out = {}
    names = [("ours", OURS["nhabe"] + "__cls_qm_tta"), ("reg_tta", OURS["nhabe"] + "__tta"), ("reg", OURS["nhabe"]), ("unet", "unet"), ("sprog", "sprog"), ("linda", "linda"), ("steps", "steps"), ("persistence", "persistence"),
             ("rainnet", "rainnet"), ("lk", "lk")]
    for lab, key in names:
        f = ROOT / "results/nhabe/score" / f"{key}_gauge_pairs.parquet"
        if not f.exists(): continue
        d = pd.read_parquet(f); o = dict(n60=int((d.lead == 6).sum()), stations=int(d.station.nunique()))
        for l in (3, 6, 12):
            x = d[d.lead == l]; o[f"r{10*l}"] = r3(np.corrcoef(x.pred, x.obs)[0, 1]); wet = x[x.obs > 0]; o[f"n_wet{10*l}"] = int(len(wet))
        out[lab] = o
    # Day-block bootstrap. The pair files list, window after window in the order of the test set, the pairs of lead 1..12; a new window starts where the lead
    # time falls back. Pooled correlations are recomputed from the daily sums of each resample; differences use the same resampled days.
    ref = ours("nhabe"); udays, Wd, _ = weights("nhabe"); dinv = np.unique(ref["day"], return_inverse=True)[1]; D = len(udays); suff = {}; obs0 = None
    for lab, key in names:
        f = ROOT / "results/nhabe/score" / f"{key}_gauge_pairs.parquet"
        if not f.exists(): continue
        d = pd.read_parquet(f); lead = d.lead.to_numpy(); w = np.concatenate([[0], np.cumsum(np.diff(lead) < 0)]); assert w.max() + 1 == len(ref["day"]), (lab, w.max() + 1)
        assert np.array_equal(load("nhabe", key)["start"], ref["start"]); obs = d.obs.to_numpy(); obs0 = obs if obs0 is None else obs0; assert np.array_equal(obs, obs0), lab
        g = dinv[w]; pr = d.pred.to_numpy()
        for l in (3, 6, 12):
            m = lead == l; gg, x, y = g[m], pr[m], obs[m]
            suff[lab, l] = np.stack([np.bincount(gg, minlength=D), np.bincount(gg, x, D), np.bincount(gg, y, D), np.bincount(gg, x * x, D), np.bincount(gg, y * y, D), np.bincount(gg, x * y, D)], 1)
    def corr(a):
        n, sx, sy, sxx, syy, sxy = np.moveaxis(a, -1, 0); return (n * sxy - sx * sy) / np.sqrt((n * sxx - sx ** 2) * (n * syy - sy ** 2))
    boot = {k: corr(Wd @ v) for k, v in suff.items()}
    for (lab, l), b in boot.items():
        lo, hi = ci(b); out[lab][f"r{10*l}_lo"], out[lab][f"r{10*l}_hi"] = r3(lo), r3(hi); assert abs(corr(suff[lab, l].sum(0)) - out[lab][f"r{10*l}"]) < 1e-6
    out["diff"] = {}
    for a, b in (("ours", "unet"), ("ours", "linda"), ("ours", "sprog"), ("reg_tta", "ours"), ("reg_tta", "unet")):
        if (a, 6) not in boot or (b, 6) not in boot: continue
        e = {}
        for l in (3, 6, 12):
            dd = boot[a, l] - boot[b, l]; lo, hi = ci(dd); e[f"r{10*l}"] = dict(d=r3(out[a][f"r{10*l}"] - out[b][f"r{10*l}"]), lo=r3(lo), hi=r3(hi), sig=bool(lo > 0 or hi < 0))
        out["diff"][f"{a}-{b}"] = e
    out["n_days"] = int(D); out["n_windows"] = int(len(ref["day"]))
    return out


def cost():
    out = {}
    for ds in DATASETS:
        out[ds] = {}
        for f in sorted((ROOT / "results" / ds / "score").glob("*.json")):
            n = f.stem
            if any(k in n for k in ("loyo", "_s1", "_s2")): continue
            j = json.load(open(f)); out[ds][n] = dict(params_M=r3(j.get("params_M", float("nan"))), sec=r3(j.get("sec_per_seq", float("nan"))))
        for tag in (OURS[ds], "unet"):
            for root in (ROOT / "results" / ds / tag, ROOT / "results/v3" / tag, ROOT / "results/cmp" / tag):
                if (root / "meta.json").exists():
                    m = json.load(open(root / "meta.json")); out[ds][f"train_{tag}"] = dict(minutes=r3(m.get("minutes")), train_seqs=m.get("train_seqs"), val_seqs=m.get("val_seqs"), epochs=m.get("epochs")); break
    return out


def md_table(path):
    rows = [l for l in open(path) if l.startswith("|") and not set(l.strip()) <= set("|-: ")]
    hdr = [c.strip() for c in rows[0].strip().strip("|").split("|")]; out = {}
    for l in rows[1:]:
        c = [x.strip() for x in l.strip().strip("|").split("|")]; out[c[0]] = {k: (float(v) if re.fullmatch(r"-?[\d.]+(e-?\d+)?", v) else None) for k, v in zip(hdr[1:], c[1:])}
    return out


def ablations():
    v3 = md_table(ROOT / "results/v3/summary.md"); imp = md_table(ROOT / "results/imp/summary.md"); out = dict(v3={}, imp={})
    keep = ("csi20_30", "csi20_60", "csi20_120", "csi30_30", "csi30_60", "csi30_120", "csi40_30", "csi40_60", "mae_60", "gcorr_60", "val_csi20", "train_min")
    for k, v in v3.items(): out["v3"][k] = {a: v.get(a) for a in keep}
    for k, v in imp.items(): out["imp"][k] = {a: v.get(a) for a in keep}
    # Seed variance of a single-head regression U-Net: the third cumulative row of the recipe table (training years only, augmentation, 16 epochs, no weight
    # averaging) was trained with seeds 0, 1 and 2 in the improvement round. CSI and frequency bias come from the grid files of the same evaluation runs
    # (2320 test windows), before and after quantile mapping; the frequency bias of three alternatives at 30 dBZ and 60 min comes from the same source.
    def cell(name, thr, lead):
        g = pd.read_csv(ROOT / "results/imp" / f"{name}_grid.csv"); r = g[(g.thr == thr) & (g.lead == lead)].iloc[0]; return dict(csi=r3(r.csi), bias=r3(r.bias))
    out["seeds"] = {key: [{f"{t}_{10 * l}": cell(f"unet_aug16{s}{suf}", t, l) for t in (20, 30, 40) for l in (3, 6, 12)} for s in ("", "_s1", "_s2")] for key, suf in (("raw", ""), ("qm", "_qm"))}
    for key, suf in (("raw", ""), ("qm", "_qm")):
        for i, s in enumerate(("", "_s1", "_s2")):
            meta = json.load(open(ROOT / "results/imp" / f"unet_aug16{s}" / "meta.json")); meta = meta.get("args", meta)
            assert meta["seed"] == i and meta["epochs"] == 16 and json.load(open(ROOT / "results/imp" / f"unet_aug16{s}" / "eval_meta.json"))["n_test"] == 2320
            out["seeds"][key][i]["mae_60"] = imp[f"unet_aug16{s}{suf}"]["mae_60"]
    out["bias30_60"] = {a: cell(a, 30, 6)["bias"] for a in ("unet_nin6", "unet_w16", "unet_csi")}
    return out


def confirm():
    """Scores on the disjoint confirmation set (results/v3_confirm), read from the grid/mae csv written by scripts/nhabe_ablation/eval_design.py."""
    out = {}
    for name in ("unet_2022_aug16_ft_csi__qm_tta", "v3_cls__cls_qm_tta", "v3_cls_e32__cls_qm_tta"):
        g = pd.read_csv(ROOT / "results/v3_confirm" / f"{name}_grid.csv"); m = pd.read_csv(ROOT / "results/v3_confirm" / f"{name}_mae.csv")
        o = {}
        for t in (20, 30, 40):
            for l in (3, 6, 12): o[f"csi{t}_{10*l}"] = r3(g[(g.thr == t) & (g.lead == l)].csi.iloc[0])
        o["mae_60"] = r3(m[m.lead == 6].mae.iloc[0]); out[name] = o
    return out


def law_summary():
    """Proposition 1 over all cells of the three datasets: agreement of the closed-form level with the fitted threshold (validation set, in sample) and with the
    best threshold of the test year (out of sample), the CSI lost by each threshold choice, and the score predicted from the forecast probabilities alone."""
    c = [v for ds in DATASETS if ds in S for v in S[ds]["op"]["cells"].values()]; g = lambda f: np.array([f(v) for v in c], float)
    th, pin, pt = g(lambda v: v["law"]["theta_ho"]), g(lambda v: v["holdout"]["p_fine"]), g(lambda v: v["law"]["p_test"])
    def dev(a, b): d = np.abs(a - b); return dict(mean=r3(d.mean()), median=r3(np.median(d)), max=r3(d.max()), within02=r3((d <= 0.02).mean()), corr=r3(np.corrcoef(a, b)[0, 1]))
    out = dict(n=len(c), level_min=r3(min(th.min(), pt.min())), level_max=r3(max(th.max(), pt.max())), in_sample=dev(th, pin), out_of_sample=dev(th, pt),
               pred_theta=dev(g(lambda v: v["law"]["theta_pred"]), pt), pred_csi=dev(g(lambda v: v["law"]["csi_pred"]), g(lambda v: v["law"]["csi_test"])))
    for k in ("loss_closed", "loss_fine", "loss_coarse"): x = g(lambda v: v["law"][k]); out[k] = dict(mean=r3(x.mean()), max=r3(x.max()))
    return out


def diagnostics(ds):
    """Further diagnostics of the composite field and of the probabilities (all from the decoding-study histograms and score files):
    pile      share of the pixels at or above each event threshold that lie in the first histogram bin above it (width RW), at 60 min
    single    the composite against the decision of the single classifier of each event (the composite also reaches tau_k where a higher classifier fires)
    rel       Murphy decomposition of the Brier score of the exceedance probabilities in 20 bins: reliability and resolution relative to the uncertainty,
              for every event and lead time, and the reliability table in 10 bins at 60 and 120 min with day-block intervals of the observed frequency"""
    h = hist(ds); names = [str(n) for n in h["marg_names"]]; m = h["marg"].astype(np.float64); RW = float(h["RW"]); out = dict(pile={}, single={}, rel={})
    for nm in ("obs", "plain_qm", "reg_qm_tta", "comp", "comp_b1"):
        i = names.index(nm); out["pile"][nm] = [r3(m[i, L60, int(round(t / RW))] / max(m[i, L60, int(round(t / RW)):].sum(), 1)) for t in THR[ds]]
    out["pile_bin"] = RW
    C = S[ds]["op"]["cells"]
    for v, op in (("comp", "cls_csi"), ("comp_b1", "cls_b1")):
        s = summarize(load(ds, "@" + v)); r = load(ds, "@" + v); db, dc = [], []
        for k, t in enumerate(THR[ds]):
            j = tidx(r, t); db += [s["bias"][l, j] - C[f"{k}_{l}"][op]["bias"] for l in range(12)]; dc += [s["csi"][l, j] - C[f"{k}_{l}"][op]["csi"] for l in range(12)]
        out["single"][v] = dict(dbias_min=r3(min(db)), dbias_max=r3(max(db)), dcsi_min=r3(min(dc)), dcsi_max=r3(max(dc)))
    teP = h["te_pT"]; NP = teP.shape[-2]; p = (np.arange(NP) + 0.5) / NP; _, Wd, _ = weights(ds); tot = teP.sum(0).astype(np.float64)
    def decomp(neg, pos, nb):
        n = neg + pos; N = n.sum(); base = pos.sum() / N; unc = base * (1 - base); g = np.minimum((p * nb).astype(int), nb - 1)
        nbk, pbk, fbk = np.bincount(g, n, nb), np.bincount(g, pos, nb), np.bincount(g, n * p, nb); ok = nbk > 0; f, o = fbk[ok] / nbk[ok], pbk[ok] / nbk[ok]
        return (nbk[ok] * (f - o) ** 2).sum() / N / unc, (nbk[ok] * (o - base) ** 2).sum() / N / unc, 1 - (neg * p ** 2 + pos * (1 - p) ** 2).sum() / N / unc
    R = np.array([[decomp(tot[k, l, :, 0], tot[k, l, :, 1], 20) for l in range(12)] for k in range(len(THR[ds]))])     # (K, 12, 3)
    out["rel"].update(rel_unc=[[r3(x) for x in r] for r in R[..., 0]], res_unc=[[r3(x) for x in r] for r in R[..., 1]], bss=[[r3(x) for x in r] for r in R[..., 2]], max_rel_unc=r3(R[..., 0].max()), bins={})
    g10 = np.minimum((p * 10).astype(int), 9)
    for k in range(len(THR[ds])):
        for l in (L60, L120):
            dd = np.zeros((teP.shape[0], 10, 2)); np.add.at(dd, (slice(None), g10), teP[:, k, l].astype(np.float64)); n = dd.sum(-1).sum(0); pos = dd[..., 1].sum(0)
            f = np.bincount(g10, tot[k, l].sum(-1) * p, 10) / np.maximum(n, 1); b = Wd @ dd.reshape(len(dd), -1); b = b.reshape(len(b), 10, 2); ob = b[..., 1] / np.maximum(b.sum(-1), 1); lo, hi = ci(ob)
            out["rel"]["bins"][f"{k}_{10*(l+1)}"] = dict(n=[int(x) for x in n], f=[r3(x) for x in f], o=[r3(x) for x in pos / np.maximum(n, 1)], lo=[r3(x) for x in lo], hi=[r3(x) for x in hi])
    return out


_LAM = {}


def lam_study():
    """Sensitivity to the weight of the classification loss (analysis/lambda_study.py): the composite and the quantile-mapped regression head (both with TTA) of
    networks trained with a quarter and with four times the weight, scored by the project scorer, with paired differences to the reported model scored in the
    same way (the reference of the regression head is rescored by lambda_study.py; without that file the decoding-study variant is used and flagged)."""
    out = {}
    for ds in DATASETS:
        d = OUT / "lam" / "results" / ds / "score"; o = {}
        get = lambda f: _LAM.setdefault(str(f), dict(np.load(f)))
        for fac, tag in (("0.25", "lam250"), ("4", "lam4000")):
            e = {}
            for what in ("cls_qm_tta", "qm_tta"):
                f = d / f"{tag}__{what}.npz"
                if not f.exists(): continue
                fr = d / f"{OURS[ds]}__qm_tta.npz"; same = what == "cls_qm_tta" or fr.exists()
                ref = load(ds, OURS[ds] + "__cls_qm_tta") if what == "cls_qm_tta" else (get(fr) if fr.exists() else load(ds, "@reg_qm_tta"))
                res = get(f); assert np.array_equal(res["start"], ref["start"]), (ds, tag, what)
                e[what] = {k: v for k, v in row(ds, res, ref).items() if isinstance(v, dict) and "v" in v}; e[what]["same_scorer"] = bool(same)
            if e: o[fac] = e
        if o: out[ds] = o
    return out


_SEED = {}


def baseline_seeds():
    """Training seeds of the plain-recipe U-Net baseline (analysis/seed_study.py, scored by analysis/baseline_qm.py into analysis/out/seeds/): raw and
    quantile-mapped CSI of every seed in the nine cells, frequency bias and MAE at 60 min, and the paired differences of every quantile-mapped seed to both
    RainCatcher variants (d = seed minus RainCatcher, as in qm_baselines). Seed 0 is the baseline of the tables, rescored in the same call as a control."""
    out = {}
    for ds in DATASETS:
        d = OUT / "seeds"; o = {}; get = lambda f: _SEED.setdefault(str(f), dict(np.load(f)))
        if not (d / f"{ds}__qm_unet_s1.npz").exists(): continue
        ref, b1 = ours(ds), load(ds, "@comp_b1")
        for s, tag in ((0, "unet"), (1, "unet_s1"), (2, "unet_s2")):
            if not (d / f"{ds}__qm_{tag}.npz").exists(): continue
            r = get(d / f"{ds}__qm_{tag}.npz"); raw = load(ds, "unet") if s == 0 else get(d / f"{ds}__raw_{tag}.npz")
            assert np.array_equal(r["start"], ref["start"]) and np.array_equal(raw["start"], ref["start"]), (ds, tag)
            if s == 0: assert np.array_equal(r["counts"], load(ds, "@qm_unet")["counts"]), f"{ds}: the control run does not reproduce the quantile-mapped baseline"
            e = {}; sq, sr = summarize(r), summarize(raw)
            for name, l, i in CELLS9:
                t = LMH[ds][i]; x = paired(r, ref, "csi", l, t, ds); y = paired(r, b1, "csi", l, t, ds)
                e[name] = dict(qm=r3(stat(r, "csi", l, t)), raw=r3(stat(raw, "csi", l, t)), d=r3(x[0]), sig=x[3], d_b1=r3(y[0]), sig_b1=y[3])
            for c, t in zip("LMH", LMH[ds]): e[f"bias{c}60"] = dict(qm=r3(sq["bias"][L60, tidx(r, t)]), raw=r3(sr["bias"][L60, tidx(raw, t)]))
            e["mae60"] = dict(qm=r3(sq["mae"][L60]), raw=r3(sr["mae"][L60]))
            if s:
                meta = json.load(open(d / "results" / ds / tag / "meta.json")); a0 = json.load(open(ROOT / "results" / ds / "unet" / "meta.json"))["args"]
                assert meta["args"]["seed"] == s and meta["recipe"] == "r1" and all(meta["args"][k] == a0[k] for k in a0 if k not in ("seed", "tag")), (ds, tag)
            o[str(s)] = e
        if len(o) > 1: out[ds] = o
    return out


def ours_seeds():
    """Regression head of the three RainCatcher seeds after quantile mapping with TTA (analysis/seed_reg.py, project scorer; row (5) of the decoding table) next
    to the stored composite of the same seed (row (8)): CSI in the nine cells. ref_maxdiff is the largest difference, over the nine cells, between the score of
    seed 0 and the row reg_qm_tta of the decoding study, which the tables use."""
    out = {}
    for ds in DATASETS:
        d = OUT / "seeds" / "results" / ds / "score"; o = {}; get = lambda f: _SEED.setdefault(str(f), dict(np.load(f)))
        for s, suf in ((0, ""), (1, "_s1"), (2, "_s2")):
            f = d / f"{OURS[ds]}{suf}__qm_tta.npz"
            if not f.exists(): continue
            r, c = get(f), load(ds, f"{OURS[ds]}{suf}__cls_qm_tta"); assert np.array_equal(r["start"], c["start"]), (ds, suf)
            o[str(s)] = {name: dict(reg=r3(stat(r, "csi", l, LMH[ds][i])), comp=r3(stat(c, "csi", l, LMH[ds][i]))) for name, l, i in CELLS9}
        if len(o) == 3:
            ref = load(ds, "@reg_qm_tta"); o["ref_maxdiff"] = r3(max(abs(stat(get(d / f"{OURS[ds]}__qm_tta.npz"), "csi", l, LMH[ds][i]) - stat(ref, "csi", l, LMH[ds][i])) for name, l, i in CELLS9))
            out[ds] = o
    return out


def hold_days(ds):
    """the validation windows used for calibration and the number of days they lie on"""
    from raincatcher.datasets import Dataset
    with contextlib.redirect_stdout(io.StringIO()):
        d = Dataset(ds); idx = d.index(); va = d.val_split(idx)
    return dict(n_hold_days=int(len(np.unique(idx["day"].to_numpy()[va]))), n_hold_check=int(len(va)))


if __name__ == "__main__":
    import sys
    part = [a for a in sys.argv[1:] if not a.startswith("-")]
    if part:
        # Partial update of an existing stats.json, for results that arrive later than the rest: "thr" or "thr:<dataset>"
        # (thresholds, FSS and probability statistics, which read the exact STEPS rerun of analysis/steps_prob.py), "lam"
        # (analysis/lambda_study.py), "abl" (the ablation summaries), "bseeds" (analysis/seed_study.py) and "oseeds" (analysis/seed_reg.py). Everything else is kept; a run without arguments
        # recomputes the whole file.
        S.update(json.load(open(OUT / "stats.json")))
        for item in part:
            what, _, sel = item.partition(":")
            if what == "lam": S["lam"] = lam_study()
            elif what == "bseeds": S["bseeds"] = baseline_seeds()
            elif what == "oseeds": S["oseeds"] = ours_seeds()
            elif what == "abl": S["ablations"] = ablations()
            elif what == "thr":
                for ds in ([sel] if sel else DATASETS): print("== thr", ds, flush=True); S[ds]["thr"] = thresholds_fss_prob(ds)
            else: raise SystemExit("partial update: 'thr', 'thr:<dataset>', 'lam', 'abl', 'bseeds' or 'oseeds'")
        json.dump(S, open(OUT / "stats.json", "w"), indent=1); print("updated", OUT / "stats.json", "(" + ", ".join(part) + ")"); raise SystemExit(0)
    for ds in DATASETS:
        if not (OUT / f"{ds}__hist.npz").exists(): print("skip", ds, "(decoding study missing)"); continue
        print("==", ds, flush=True)
        S[ds] = dict(main=main_tables(ds), thr=thresholds_fss_prob(ds), op=op_analysis(ds), spectra=spectra(ds), strata=strata(ds), seeds=seeds(ds), qm=qm_baselines(ds))
        h = hist(ds); S[ds]["calib"] = dict(pstar=[[r3(x) for x in r] for r in h["pstar_saved"]], p_b1=[[r3(x) for x in r] for r in h["p_b1"]], p_fine=[[r3(x) for x in r] for r in h["p_fine"]],
                                           pstar_1=[[r3(x) for x in r] for r in h["pstar_1"]], n_hold=int(h["n_hold"]), n_seq=int(h["n_seq"]), n_days=int(len(h["days"])), mask_frac=r3(h["mask"].mean()), n_mask=int(h["mask"].sum()), **hold_days(ds))
        assert S[ds]["calib"]["n_hold_check"] == S[ds]["calib"]["n_hold"], "validation windows differ from the calibration run"
        S[ds]["diag"] = diagnostics(ds); S[ds]["sweep"] = sweep_baselines(ds)
    S["loyo"] = loyo(); S["gauges"] = gauges(); S["cost"] = cost(); S["ablations"] = ablations(); S["confirm"] = confirm(); S["law"] = law_summary(); S["lam"] = lam_study(); S["bseeds"] = baseline_seeds(); S["oseeds"] = ours_seeds()
    print("== multiplicity", flush=True); S["multi"] = multiplicity()
    json.dump(S, open(OUT / "stats.json", "w"), indent=1)
    print("saved", OUT / "stats.json")
