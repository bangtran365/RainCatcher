#!/usr/bin/env python
"""Network baselines at a common operating point, and the data needed to evaluate Proposition 2.

1. Baselines + quantile mapping. For every network baseline of the manuscript (seven architectures with the plain recipe and
   exPreCast with the recipe of its authors), a quantile mapping is fitted on the validation set exactly as scripts/score.py
   --calib does (every 5th pixel in both directions, floored fields, one map per lead time) and the mapped output is scored on
   the test set. The raw output is scored as well and must reproduce results/<ds>/score/<tag>.npz.
       analysis/out/<ds>__qm_<tag>.npz          per-sequence score file of the mapped output (format of raincatcher.verification)
       analysis/out/<ds>__qmfit.npz             the fitted maps (pq_<tag>, oq_<tag>)
2. Conditional distribution of the observation. For the dual-head model (8-pass test-time augmentation), the histogram of the
   observed intensity by exceedance-probability bin, per classifier threshold and lead time, on the test year:
       analysis/out/<ds>__level.npz             h[K, L, NPB, NR] (probability bin x observed-value bin), bin geometry
   From it the level D-/(D- + D+) of Proposition 2 is evaluated offline for the training loss (analysis/make_stats.py).
3. Threshold sweeps (--sweep, or --sweep_only to skip 1 and 2). For every network baseline, the histogram of its raw output by
   observed intensity band, per lead time: per day on the test year and pooled on the validation set (the format of te_rp / ho_rp
   of analysis/decoding_study.py, which the U-Net must reproduce). From it every baseline can be thresholded per event at its own
   unit-bias or CSI-optimal level, fitted on the validation set (analysis/make_stats.py).
       analysis/out/<ds>__sweep.npz             te_<tag>[D, L, NR, K+1], ho_<tag>[L, NR, K+1], days

4. Further training seeds of a baseline (analysis/seed_study.py): --extra_root names an additional directory that is searched for
   <tag>/best.pt, and --out another output directory (both absolute, or relative to the project root). A tag without a stored
   raw score in results/<ds>/score/ has nothing to reproduce; its raw score is written as <out>/<ds>__raw_<tag>.npz.

Nothing under results/ is written or modified.
usage (from anywhere):  python analysis/baseline_qm.py --ds nhabe [--tags convlstm,simvp] [--no_level] [--sweep | --sweep_only]
                        python analysis/baseline_qm.py --ds taasrad --tags unet,unet_s1,unet_s2 --no_level --extra_root <dir> --out <dir>
"""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import argparse, os, json, time, numpy as np, torch, torch.nn as nn
os.chdir(ROOT)
from raincatcher.datasets import Dataset, N_IN, N_OUT, valid_tensor, score_mask
from raincatcher.unet import denorm
from raincatcher.utils import fit_qm
from raincatcher.backbones import build as build_backbone
from raincatcher.core import Cfg, build_model, build_inputs, dihedral_inputs
from raincatcher.verification import SeqAcc, summarize

TAGS = "convlstm,predrnn,simvp,rainnet,smaat_unet,exprecast,exprecast_native,unet"
ap = argparse.ArgumentParser(); ap.add_argument("--ds", default="nhabe"); ap.add_argument("--tags", default=TAGS); ap.add_argument("--no_level", action="store_true")
ap.add_argument("--gpu_frac", type=float, default=0.8); ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--sweep", action="store_true"); ap.add_argument("--sweep_only", action="store_true")
ap.add_argument("--extra_root", default=None); ap.add_argument("--out", default=None)
A = ap.parse_args(); dev = "cuda"; SWEEP = A.sweep or A.sweep_only; FULL = not A.sweep_only
if A.sweep_only: A.no_level = True
torch.cuda.set_per_process_memory_fraction(A.gpu_frac); torch.set_num_threads(max(4, os.cpu_count() * 3 // 10))
OUT = pathlib.Path(A.out).resolve() if A.out else pathlib.Path(__file__).resolve().parent / "out"; OUT.mkdir(parents=True, exist_ok=True)
OURS = dict(nhabe="v3_cls_e32", sevir="v4_cls", taasrad="v4_cls")[A.ds]
t_start = time.time()


class SingleHead(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return dict(reg=self.m(x[:, :N_IN], x[:, N_IN:N_IN + 1]), cls=None)


def load(tag):
    roots = [ROOT / "results" / A.ds] + ([ROOT / "results/v3", ROOT / "results/imp", ROOT / "results/cmp"] if A.ds == "nhabe" else [])
    if A.extra_root: roots.append(pathlib.Path(A.extra_root).resolve())
    for root in (r / tag for r in roots):
        if (root / "best.pt").exists(): break
    else: raise FileNotFoundError(tag)
    meta = json.load(open(root / "meta.json")); sd = torch.load(root / "best.pt", map_location=dev)
    if "cfg" in meta: cfg = Cfg.from_dict(meta["cfg"]); m = build_model(cfg)
    else:
        name = meta.get("model", "unet"); assert int(meta.get("n_in", 4)) == N_IN and not (meta.get("args") or {}).get("ch")
        cfg = Cfg(arch=name); m = SingleHead(build_backbone(name, N_IN, N_OUT)); sd = {"m." + k: v for k, v in sd.items()}
    m.load_state_dict(sd); print(f"loaded {tag} from {root.relative_to(ROOT) if root.is_relative_to(ROOT) else root}: {cfg}", flush=True)
    return cfg, m.to(dev).eval(), {k: meta[k] for k in ("train_years", "hold_year", "test_year") if k in meta}


tags = [t for t in A.tags.split(",") if t]
models = {t: load(t) for t in tags}
cfg_o, m_o, years_o = load(OURS)
for t, (_, _, y) in models.items(): assert not y or not years_o or y == years_o, f"{t} was trained on another split: {y} vs {years_o}"
ds = Dataset(A.ds, **years_o); S = ds.spec; K = len(S.thr); L = N_OUT
index = ds.index(); mask_np = ds.mask(); mask = torch.from_numpy(mask_np).to(dev)[None, None].float(); mb = mask.bool()
thr_t = torch.tensor(S.thr, device=dev, dtype=torch.float32)
RW = 0.25 if A.ds == "sevir" else 0.0625; NR = int(round(S.vmax / RW)); NPB = 200


class DS(torch.utils.data.Dataset):
    def __init__(self, frames, starts, sub): self.f, self.s, self.sub = frames, starts, sub
    def __len__(self): return len(self.s)
    def __getitem__(self, i):
        s = self.s[i]; return torch.from_numpy(np.ascontiguousarray(ds.decode(self.f[s: s + N_IN + N_OUT]))), valid_tensor(ds.target_valid(self.sub, s))


def loader(frames, starts, sub):
    return torch.utils.data.DataLoader(DS(frames, starts, sub), batch_size=A.batch, shuffle=False, num_workers=8, pin_memory=True)


@torch.no_grad()
def reg_one(cfg, m, f):
    """regression output of one pass in field units (B,12,H,W), as scripts/score.py without --tta."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return denorm(m(build_inputs(f[:, :N_IN], mask, cfg, None, None))["reg"].float(), S.vmax)


@torch.no_grad()
def prob_tta(cfg, m, f):
    """exceedance probabilities averaged over the 8 dihedral transforms (B,K,12,H,W), as raincatcher.core.predict_fields."""
    probs = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = build_inputs(f[:, :N_IN], mask, cfg, None, None)
        for k in range(4):
            for fl in (False, True):
                c = torch.sigmoid(m(dihedral_inputs(x, k, fl, cfg))["cls"].float()); c = c.flip(4) if fl else c; probs.append(torch.rot90(c, -k, (3, 4)))
    return torch.stack(probs).mean(0)


def qm_apply(x, pq, oq):
    i = torch.searchsorted(pq, x.reshape(-1).contiguous()).clamp(1, len(pq) - 1); x0, x1 = pq[i - 1], pq[i]; y0, y1 = oq[i - 1], oq[i]
    y = y0 + (y1 - y0) * (x.reshape(-1) - x0) / (x1 - x0 + 1e-6)
    y = torch.where(x.reshape(-1) < pq[0], torch.zeros_like(y), torch.where(x.reshape(-1) > pq[-1], oq[-1].expand_as(y), y))
    return y.view_as(x)


def floor_(r): return torch.where(r < S.floor, 0.0, r)


class QMFit:
    """Same sampling as scripts/score.py: every 5th pixel in both directions, floored fields, per lead."""
    def __init__(self): self.sl = (slice(None, None, 5), slice(None, None, 5)); self.ms = mask_np[self.sl]; self.pv = [[] for _ in range(L)]; self.ov = [[] for _ in range(L)]
    def update(self, r, y, sm):
        rc = floor_(r)[:, :, self.sl[0], self.sl[1]].cpu().numpy(); yc = floor_(y)[:, :, self.sl[0], self.sl[1]].cpu().numpy()
        ms = sm.expand(r.shape[0], L, -1, -1)[:, :, self.sl[0], self.sl[1]].cpu().numpy()      # = self.ms per window and lead under the old rule
        for k in range(L): self.pv[k].append(rc[:, k][ms[:, k]]); self.ov[k].append(yc[:, k][ms[:, k]])
    def fit(self):
        fits = [fit_qm(np.concatenate(self.pv[k]), np.concatenate(self.ov[k])) for k in range(L)]
        return np.stack([a for a, _ in fits]), np.stack([b for _, b in fits])


class HistR:
    """Histogram of a field value by observed intensity band (0..K): h[D, L, NR, K+1] (as in analysis/decoding_study.py)."""
    def __init__(self, D): self.h = torch.zeros(D, L, NR, K + 1, dtype=torch.int64, device=dev)
    def update(self, d, r, y, mm):
        B = r.shape[0]; n = B * L * NR * (K + 1); bl = (torch.arange(B, device=dev)[:, None] * L + torch.arange(L, device=dev)[None])[:, :, None, None]
        rb = (r / RW).floor().long().clamp_(0, NR - 1); band = sum((y >= thr_t[k]).long() for k in range(K))
        idx = torch.where(mm, (bl * NR + rb) * (K + 1) + band, n)
        self.h.index_add_(0, d, torch.bincount(idx.flatten(), minlength=n + 1)[:n].view(B, L, NR, K + 1))


# ============================================================================= 1. validation pass: quantile maps of the baselines
vsub, vframes = ds.frames((S.hold_year,), index); va = ds.val_split(vsub); fit = {t: QMFit() for t in tags}
ho = {t: HistR(1) for t in tags} if SWEEP else {}; zero = torch.zeros(A.batch, dtype=torch.long, device=dev)
for f, vv in loader(vframes, va, vsub):
    f = f.to(dev); y = f[:, N_IN:]; sm = score_mask(mask, vv)
    for t, (cfg, m, _) in models.items():
        r = reg_one(cfg, m, f)
        if FULL: fit[t].update(r, y, sm)
        if SWEEP: ho[t].update(zero[: len(f)], r, y, sm)
del vframes
if FULL:
    qm_np = {t: fit[t].fit() for t in tags}
    qm = {t: [(torch.tensor(pq[k], device=dev), torch.tensor(oq[k], device=dev)) for k in range(L)] for t, (pq, oq) in qm_np.items()}
del fit
print(f"validation set: {len(va)} windows, {len(tags)} baselines ({time.time()-t_start:.0f}s)", flush=True)

# ============================================================================= 2. test pass
sub, frames = ds.frames((S.test_year,), index); test = ds.test_split(sub, confirm=False, subset=1)
day = sub["day"].to_numpy(); import pandas as pd; tsec = (sub["t"] - pd.Timestamp("2000-01-01")).dt.total_seconds().to_numpy()
seq_day = day[test + N_IN]; udays, dinv = np.unique(seq_day, return_inverse=True); dinv_t = torch.from_numpy(dinv).to(dev)
te = {t: HistR(len(udays)) for t in tags} if SWEEP else {}
has_ref = {t: (ROOT / "results" / A.ds / "score" / f"{t}.npz").exists() for t in tags}          # a stored raw score to reproduce
acc_raw = {t: SeqAcc(L, S.thr_score, scales=(1,), floor=S.floor, dev=dev) if has_ref[t] else SeqAcc(L, S.thr_score, floor=S.floor, dev=dev) for t in tags}
acc_qm = {t: SeqAcc(L, S.thr_score, floor=S.floor, dev=dev) for t in tags}
hist = torch.zeros(K, L, NPB, NR, dtype=torch.int64, device=dev)
lead_off = torch.arange(L, device=dev)[None, :, None, None]
b0 = 0; t1 = time.time()
for f, vv in loader(frames, test, sub):
    f = f.to(dev); y = f[:, N_IN:]; sm = score_mask(mask, vv)
    for t, (cfg, m, _) in models.items():
        r = reg_one(cfg, m, f)
        if SWEEP: te[t].update(dinv_t[b0: b0 + len(f)], floor_(r), y, sm)
        if not FULL: continue
        acc_raw[t].update(floor_(r), y, sm)
        rq = floor_(r); rq = torch.stack([qm_apply(rq[:, k], *qm[t][k]) for k in range(L)], 1); acc_qm[t].update(floor_(rq), y, sm)
    if not A.no_level:
        p = prob_tta(cfg_o, m_o, f); yb = (y / RW).floor().long().clamp_(0, NR - 1)
        for k in range(K):
            pb = (p[:, k].double() * NPB).floor().long().clamp_(0, NPB - 1)
            idx = torch.where(sm, (lead_off * NPB + pb) * NR + yb, L * NPB * NR)
            hist[k] += torch.bincount(idx.flatten(), minlength=L * NPB * NR + 1)[: L * NPB * NR].view(L, NPB, NR)
    b0 += len(f)
    if (b0 // len(f)) % 50 == 0: print(f"  test {b0}/{len(test)} ({time.time()-t1:.0f}s)", flush=True)
print(f"test pass: {len(test)} sequences ({time.time()-t1:.0f}s)", flush=True)

if SWEEP:
    np.savez_compressed(OUT / f"{A.ds}__sweep.npz", **{f"te_{t}": te[t].h.cpu().numpy().astype(np.uint32) for t in tags}, **{f"ho_{t}": ho[t].h[0].cpu().numpy() for t in tags},
                        days=udays, seq_day=seq_day, start=test, thr=np.array(S.thr), RW=RW, NR=NR, n_seq=len(test), n_hold=len(va))
    hf = OUT / f"{A.ds}__hist.npz"
    if "unet" in tags and hf.exists():      # the plain U-Net of the decoding study must be reproduced exactly
        h = np.load(hf); print("sweep: U-Net histograms identical to the decoding study: test", bool(np.array_equal(h["te_rp"], te["unet"].h.cpu().numpy())),
                               "| validation set", bool(np.array_equal(h["ho_rp"], ho["unet"].h[0].cpu().numpy())), "| days", bool(np.array_equal(h["days"], udays)), flush=True)
    print(f"saved {OUT / (A.ds + '__sweep.npz')}", flush=True)
SC = ROOT / "results" / A.ds / "score"; jc = [list(S.thr_score).index(t) for t in S.thr[:3]]
if FULL: print("\ntag                 " + "  ".join(f"CSI{t:g}@30/60/120" for t in S.thr[:3]) + "   MAE@60  bias@60   | reproduction of the stored raw score")
for t in (tags if FULL else []):
    raw = acc_raw[t].result(); res = acc_qm[t].result(); res.update(start=test, day=day[test + N_IN], t0=tsec[test])
    np.savez_compressed(OUT / f"{A.ds}__qm_{t}.npz", **res)
    if has_ref[t]: ref = dict(np.load(SC / f"{t}.npz")); same = bool(np.array_equal(ref["start"], test)); ident = bool(np.array_equal(raw["counts"], ref["counts"]))
    else: raw.update(start=test, day=day[test + N_IN], t0=tsec[test]); np.savez_compressed(OUT / f"{A.ds}__raw_{t}.npz", **raw)
    for lab, r in (("raw", raw), ("+QM", res)):
        s = summarize(r)
        print(f"{t:16s}{lab:4s}" + "  ".join("/".join(f"{s['csi'][l, j]:.3f}" for l in (2, 5, 11)) for j in jc) + f"   {s['mae'][5]:.3f}   " + "/".join(f"{s['bias'][5, j]:.2f}" for j in jc)
              + ("" if lab != "raw" else "   | no stored raw score; written to the output directory" if not has_ref[t] else
                 f"   | same sequences {same}; identical counts {ident}; max|dCSI| {np.abs(summarize(raw)['csi'] - summarize(ref)['csi']).max():.5f}"))
if FULL: np.savez_compressed(OUT / f"{A.ds}__qmfit.npz", **{f"pq_{t}": qm_np[t][0] for t in tags}, **{f"oq_{t}": qm_np[t][1] for t in tags}, n_hold=len(va))
if not A.no_level:
    np.savez_compressed(OUT / f"{A.ds}__level.npz", h=hist.cpu().numpy().astype(np.uint32), thr=np.array(S.thr), RW=RW, NR=NR, NPB=NPB, vmax=S.vmax, n_seq=len(test))
print(f"\nDONE {A.ds} in {(time.time()-t_start)/60:.1f} min -> {OUT}", flush=True)
