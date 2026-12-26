#!/usr/bin/env python
"""Decoding study for the TGRS manuscript.

Re-runs inference of two EXISTING checkpoints per dataset (the proposed dual-head U-Net and the plain U-Net), with the
calibration objects that the project scorer saved (quantile mapping, p*), and scores a family of decodings of the same
network outputs. Nothing under results/ is written or modified: all outputs go to analysis/out/.

What it adds to the stored scores
  1. Decodings as per-sequence score files (same format as results/<ds>/score/*.npz, so verification.summarize/bootstrap apply):
       plain            plain U-Net, raw output                                   (must reproduce results/<ds>/score/unet.npz)
       plain_qm         plain U-Net + quantile mapping fitted on the validation set
       reg              dual-head model, regression head, one pass                (must reproduce <ours>.npz)
       reg_qm           ... + quantile mapping (refitted for the single pass)
       reg_tta          regression head, 8 dihedral passes                        (must reproduce <ours>__tta.npz)
       reg_qm_tta       ... + quantile mapping (saved fit)
       comp             composite, saved p* (0.05 grid), QM, TTA                  (must reproduce <ours>__cls_qm_tta.npz)
       comp_noqm        composite without quantile mapping of the amplitude
       comp_b1          composite with unit-frequency-bias probability thresholds fitted on the validation set
       comp_p50         composite with all probability thresholds at 0.5
       comp_fine        composite with CSI-optimal thresholds on a 0.001 grid (validation set)
       comp_notta       composite from one pass (p* and QM refitted for the single pass, 0.05 grid)
  2. Per-day histograms on the test year (and aggregate ones on the validation set) of
       - the exceedance probability by observed outcome, per classifier threshold and lead (TTA and single pass)
       - the regression value (raw+TTA, QM+TTA, plain U-Net) by observed intensity band, per lead
     from which every operating point of either ranking statistic can be evaluated offline with a day-block bootstrap.
  3. Joint histogram of regression value and exceedance probability (implicit operating point of a regression head).
  4. Marginal intensity histograms and radially averaged power spectra of observation and forecasts.
  5. Per-pixel contingency maps (range dependence), per-sequence rain-area descriptors, and fields of case studies.

usage (from anywhere):  python analysis/decoding_study.py --ds nhabe [--cases 202310290940,202307271350]
"""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import argparse, os, json, time, numpy as np, pandas as pd, torch, torch.nn as nn
os.chdir(ROOT)
from raincatcher.datasets import Dataset, N_IN, N_OUT, valid_tensor, score_mask
from raincatcher.unet import denorm
from raincatcher.utils import fit_qm
from raincatcher.backbones import build as build_backbone
from raincatcher.core import Cfg, build_model, build_inputs, dihedral_inputs, PStarAcc, compose
from raincatcher.verification import SeqAcc, summarize

ap = argparse.ArgumentParser(); ap.add_argument("--ds", default="nhabe"); ap.add_argument("--cases", default="")
ap.add_argument("--gpu_frac", type=float, default=0.8); ap.add_argument("--subset", type=int, default=1); ap.add_argument("--batch", type=int, default=8)
A = ap.parse_args(); dev = "cuda"
torch.cuda.set_per_process_memory_fraction(A.gpu_frac); torch.set_num_threads(max(4, os.cpu_count() * 3 // 10))
OUT = pathlib.Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
OURS = dict(nhabe="v3_cls_e32", sevir="v4_cls", taasrad="v4_cls")[A.ds]
t_start = time.time()


class SingleHead(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return dict(reg=self.m(x[:, :N_IN], x[:, N_IN:N_IN + 1]), cls=None)


def load(tag):
    roots = [ROOT / "results" / A.ds] + ([ROOT / "results/v3", ROOT / "results/imp", ROOT / "results/cmp"] if A.ds == "nhabe" else [])
    for root in (r / tag for r in roots):
        if (root / "best.pt").exists(): break
    else: raise FileNotFoundError(tag)
    meta = json.load(open(root / "meta.json")); sd = torch.load(root / "best.pt", map_location=dev)
    if "cfg" in meta: cfg = Cfg.from_dict(meta["cfg"]); m = build_model(cfg)
    else:
        name = meta.get("model", "unet"); cfg = Cfg(arch=name); m = SingleHead(build_backbone(name, N_IN, N_OUT)); sd = {"m." + k: v for k, v in sd.items()}
    m.load_state_dict(sd); print(f"loaded {tag} from {root.relative_to(ROOT)}: {cfg}", flush=True)
    return cfg, m.to(dev).eval(), meta


cfg_o, m_o, meta_o = load(OURS); cfg_p, m_p, meta_p = load("unet")
years = {k: meta_o[k] for k in ("train_years", "hold_year", "test_year") if k in meta_o}
ds = Dataset(A.ds, **years); S = ds.spec; K = len(S.thr); L = N_OUT
assert tuple(cfg_o.thr) == tuple(S.thr)
index = ds.index(); mask_np = ds.mask(); mask = torch.from_numpy(mask_np).to(dev)[None, None].float(); mb = mask.bool()
SC = ROOT / "results" / A.ds / "score"
cal = np.load(SC / f"{OURS}__cls_qm_tta_calib.npz"); pstar_saved = np.load(SC / f"{OURS}__cls_qm_tta_pstar.npy")
qm_saved = [(torch.tensor(cal["pq"][k], device=dev), torch.tensor(cal["oq"][k], device=dev)) for k in range(L)]
thr_t = torch.tensor(S.thr, device=dev, dtype=torch.float32)

# histogram geometry: bin width is a power of two so that the classifier thresholds fall exactly on bin edges
RW = 0.25 if A.ds == "sevir" else 0.0625; NR = int(round(S.vmax / RW)); NP = 1000; CR = 8; NRC = -(-NR // CR); CP = 10; NPC = NP // CP


class DS(torch.utils.data.Dataset):
    def __init__(self, frames, starts, sub): self.f, self.s, self.sub = frames, starts, sub
    def __len__(self): return len(self.s)
    def __getitem__(self, i):
        s = self.s[i]; return torch.from_numpy(np.ascontiguousarray(ds.decode(self.f[s: s + N_IN + N_OUT]))), valid_tensor(ds.target_valid(self.sub, s))


def loader(frames, starts, sub):
    return torch.utils.data.DataLoader(DS(frames, starts, sub), batch_size=A.batch, shuffle=False, num_workers=8, pin_memory=True)


@torch.no_grad()
def forward(cfg, m, f, tta):
    """-> reg1 (B,12,H,W) field units from one pass, p1 (B,K,12,H,W)|None; with tta also the 8-pass means regT, pT."""
    regs, probs = [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = build_inputs(f[:, :N_IN], mask, cfg, None, None)
        for k in range(4 if tta else 1):
            for fl in ((False, True) if tta else (False,)):
                o = m(dihedral_inputs(x, k, fl, cfg)); r = o["reg"].float()
                regs.append(torch.rot90(r.flip(3) if fl else r, -k, (2, 3)))
                if o["cls"] is not None:
                    c = torch.sigmoid(o["cls"].float()); c = c.flip(4) if fl else c; probs.append(torch.rot90(c, -k, (3, 4)))
    out = dict(reg1=denorm(regs[0], S.vmax), p1=probs[0] if probs else None)
    if tta: out.update(regT=denorm(torch.stack(regs).mean(0), S.vmax), pT=torch.stack(probs).mean(0) if probs else None)
    return out


def qm_apply(x, pq, oq):
    i = torch.searchsorted(pq, x.reshape(-1).contiguous()).clamp(1, len(pq) - 1); x0, x1 = pq[i - 1], pq[i]; y0, y1 = oq[i - 1], oq[i]
    y = y0 + (y1 - y0) * (x.reshape(-1) - x0) / (x1 - x0 + 1e-6)
    y = torch.where(x.reshape(-1) < pq[0], torch.zeros_like(y), torch.where(x.reshape(-1) > pq[-1], oq[-1].expand_as(y), y))
    return y.view_as(x)


def floor_(r): return torch.where(r < S.floor, 0.0, r)
def qm_field(r, qm): r = floor_(r); return torch.stack([qm_apply(r[:, k], *qm[k]) for k in range(L)], 1)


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


class HistP:
    """Histogram of exceedance probability by observed outcome: h[D, K, L, NP, 2] (D = 1 for an aggregate)."""
    def __init__(self, D): self.h = torch.zeros(D, K, L, NP, 2, dtype=torch.int64, device=dev)
    def update(self, d, p, y, mm):
        B = p.shape[0]; n = B * L * NP * 2; bl = (torch.arange(B, device=dev)[:, None] * L + torch.arange(L, device=dev)[None])[:, :, None, None]
        for k in range(K):
            pb = (p[:, k].double() * NP).floor().long().clamp_(0, NP - 1); ob = (y >= thr_t[k]).long()
            idx = torch.where(mm, (bl * NP + pb) * 2 + ob, n)
            self.h[:, k].index_add_(0, d, torch.bincount(idx.flatten(), minlength=n + 1)[:n].view(B, L, NP, 2))


class HistR:
    """Histogram of a field value by observed intensity band (0..K): h[D, L, NR, K+1]."""
    def __init__(self, D): self.h = torch.zeros(D, L, NR, K + 1, dtype=torch.int64, device=dev)
    def update(self, d, r, y, mm):
        B = r.shape[0]; n = B * L * NR * (K + 1); bl = (torch.arange(B, device=dev)[:, None] * L + torch.arange(L, device=dev)[None])[:, :, None, None]
        rb = (r / RW).floor().long().clamp_(0, NR - 1); band = sum((y >= thr_t[k]).long() for k in range(K))
        idx = torch.where(mm, (bl * NR + rb) * (K + 1) + band, n)
        self.h.index_add_(0, d, torch.bincount(idx.flatten(), minlength=n + 1)[:n].view(B, L, NR, K + 1))


# ============================================================================= 1. validation pass
vsub, vframes = ds.frames((S.hold_year,), index); va = ds.val_split(vsub)
zero = torch.zeros(A.batch, dtype=torch.long, device=dev)
qf_T, qf_1, qf_p = QMFit(), QMFit(), QMFit(); pa_T, pa_1 = PStarAcc(dev, S.thr), PStarAcc(dev, S.thr)
ho_pT, ho_p1, ho_r, ho_rq, ho_rp = HistP(1), HistP(1), HistR(1), HistR(1), HistR(1)
for f, vv in loader(vframes, va, vsub):
    f = f.to(dev); y = f[:, N_IN:]; d0 = zero[: len(f)]; sm = score_mask(mask, vv)
    o = forward(cfg_o, m_o, f, True); p = forward(cfg_p, m_p, f, False)
    qf_T.update(o["regT"], y, sm); qf_1.update(o["reg1"], y, sm); qf_p.update(p["reg1"], y, sm); pa_T.update(o["pT"], y, sm); pa_1.update(o["p1"], y, sm)
    ho_pT.update(d0, o["pT"], y, sm); ho_p1.update(d0, o["p1"], y, sm); ho_r.update(d0, o["regT"], y, sm); ho_rq.update(d0, qm_field(o["regT"], qm_saved), y, sm); ho_rp.update(d0, p["reg1"], y, sm)
del vframes
pqT, oqT = qf_T.fit(); pq1, oq1 = qf_1.fit(); pqp, oqp = qf_p.fit()
pstar_T, vcsi_T = pa_T.best(); pstar_1, vcsi_1 = pa_1.best()
print(f"validation set: {len(va)} windows ({time.time()-t_start:.0f}s)")
print("  refit QM vs saved: max |d pq| = %.4f, max |d oq| = %.4f" % (np.abs(pqT - cal["pq"]).max(), np.abs(oqT - cal["oq"]).max()))
print("  refit p* equals saved p*:", bool(np.array_equal(pstar_T, pstar_saved)), "| cells that differ:", int((pstar_T != pstar_saved).sum()), flush=True)
qm_1 = [(torch.tensor(pq1[k], device=dev), torch.tensor(oq1[k], device=dev)) for k in range(L)]
qm_p = [(torch.tensor(pqp[k], device=dev), torch.tensor(oqp[k], device=dev)) for k in range(L)]


def op_points(h):
    """h (K, L, NP, 2) validation histogram -> thresholds on the 1/NP grid: unit frequency bias, CSI-optimal; and the CSI curve."""
    pos, neg = h[..., 1].astype(np.float64), h[..., 0].astype(np.float64)
    H = np.cumsum(pos[..., ::-1], -1)[..., ::-1]; F = np.cumsum(neg[..., ::-1], -1)[..., ::-1]; n_obs = pos.sum(-1, keepdims=True)   # threshold at lower edge of bin e
    csi = H / np.maximum(n_obs + F, 1); bias = (H + F) / np.maximum(n_obs, 1)
    e_b1 = np.abs(bias[..., 1:] - 1).argmin(-1) + 1; e_csi = csi[..., 1:].argmax(-1) + 1
    return (e_b1 / NP).astype(np.float32), (e_csi / NP).astype(np.float32)


p_b1, p_fine = op_points(ho_pT.h[0].cpu().numpy())
print("  p* saved   (lead 3/6/12):", {t: pstar_saved[j, [2, 5, 11]].tolist() for j, t in enumerate(S.thr)})
print("  p  bias-1  (lead 3/6/12):", {t: p_b1[j, [2, 5, 11]].round(3).tolist() for j, t in enumerate(S.thr)})
print("  p* fine    (lead 3/6/12):", {t: p_fine[j, [2, 5, 11]].round(3).tolist() for j, t in enumerate(S.thr)})
print("  p* 1 pass  (lead 3/6/12):", {t: pstar_1[j, [2, 5, 11]].tolist() for j, t in enumerate(S.thr)}, flush=True)

# ============================================================================= 2. test pass
sub, frames = ds.frames((S.test_year,), index); test = ds.test_split(sub, confirm=False, subset=A.subset)
day = sub["day"].to_numpy(); tsec = (sub["t"] - pd.Timestamp("2000-01-01")).dt.total_seconds().to_numpy()
seq_day = day[test + N_IN]; udays, dinv = np.unique(seq_day, return_inverse=True); D = len(udays); dinv_t = torch.from_numpy(dinv).to(dev)
FULL = ("plain", "plain_qm", "reg_qm_tta", "comp", "comp_b1")            # variants with all FSS scales
VARS = ("plain", "plain_qm", "reg", "reg_qm", "reg_tta", "reg_qm_tta", "comp", "comp_noqm", "comp_b1", "comp_p50", "comp_fine", "comp_notta")
acc = {v: SeqAcc(L, S.thr_score, **({} if v in FULL else dict(scales=(1,))), prob_thr=(S.thr if v == "comp" else ()), floor=S.floor, dev=dev) for v in VARS}
te_pT, te_p1, te_r, te_rq, te_rp = HistP(D), HistP(D), HistR(D), HistR(D), HistR(D)
joint = torch.zeros(K, L, NRC, NPC, dtype=torch.int64, device=dev)        # regression value (raw + TTA) x exceedance probability
MARG = ("obs", "plain", "plain_qm", "reg_tta", "reg_qm_tta", "comp", "comp_b1"); marg = torch.zeros(len(MARG), L, NR, dtype=torch.int64, device=dev)
H_, W_ = S.H, S.W; ky = torch.fft.fftfreq(H_, device=dev) * H_; kx = torch.fft.fftfreq(W_, device=dev) * W_
rid = torch.sqrt(ky[:, None] ** 2 + kx[None] ** 2).round().long().flatten(); NK = int(rid.max()) + 1; kcount = torch.bincount(rid, minlength=NK).double()
PL = (2, 5, 11); psd = torch.zeros(len(MARG), len(PL), NK, dtype=torch.float64, device=dev)
MAPV = ("plain", "reg_qm_tta", "comp", "comp_b1"); cmap_ = torch.zeros(len(MAPV), len(PL), K, 3, H_, W_, dtype=torch.float64, device=dev)   # per-pixel hits, misses, false alarms
frac = torch.zeros(len(test), 1 + L, K, dtype=torch.float32, device=dev)   # rain-area fraction >= tau_k in the last input and in each target
npx = float(mask_np.sum())
half = torch.tensor(np.full((K, L), 0.5, np.float32))


def fields(f):
    """All decodings for a batch of sequences f (B,16,H,W)."""
    o = forward(cfg_o, m_o, f, True); p = forward(cfg_p, m_p, f, False)
    rq = qm_field(o["regT"], qm_saved); rq1 = qm_field(o["reg1"], qm_1)
    V = dict(plain=p["reg1"], plain_qm=qm_field(p["reg1"], qm_p), reg=o["reg1"], reg_qm=rq1, reg_tta=o["regT"], reg_qm_tta=rq,
             comp=compose(rq, o["pT"], pstar_saved, S.thr), comp_noqm=compose(o["regT"], o["pT"], pstar_saved, S.thr), comp_b1=compose(rq, o["pT"], p_b1, S.thr),
             comp_p50=compose(rq, o["pT"], half, S.thr), comp_fine=compose(rq, o["pT"], p_fine, S.thr), comp_notta=compose(rq1, o["p1"], pstar_1, S.thr))
    return o, {k: floor_(v) for k, v in V.items()}


def marg_update(i, v, mm):
    idx = torch.where(mm, torch.arange(L, device=dev)[None, :, None, None] * NR + (v / RW).floor().long().clamp_(0, NR - 1), L * NR)
    marg[i] += torch.bincount(idx.flatten(), minlength=L * NR + 1)[: L * NR].view(L, NR)


b0 = 0; t1 = time.time()
for f, vv in loader(frames, test, sub):
    f = f.to(dev); B = len(f); y = f[:, N_IN:]; yc = floor_(y); d = dinv_t[b0: b0 + B]; sm = score_mask(mask, vv); per_lead = sm.shape[1] > 1
    o, V = fields(f)
    for v in VARS: acc[v].update(V[v], y, sm, prob=(o["pT"] if v == "comp" else None))
    te_pT.update(d, o["pT"], y, sm); te_p1.update(d, o["p1"], y, sm); te_r.update(d, o["regT"], y, sm); te_rq.update(d, V["reg_qm_tta"], y, sm); te_rp.update(d, V["plain"], y, sm)
    for k in range(K):
        rc = (o["regT"] / RW).floor().long().clamp_(0, NR - 1) // CR; pc = (o["pT"][:, k].double() * NP).floor().long().clamp_(0, NP - 1) // CP
        idx = torch.where(sm, (torch.arange(L, device=dev)[None, :, None, None] * NRC + rc) * NPC + pc, L * NRC * NPC)
        joint[k] += torch.bincount(idx.flatten(), minlength=L * NRC * NPC + 1)[: L * NRC * NPC].view(L, NRC, NPC)
    for i, name in enumerate(MARG):
        v = yc if name == "obs" else V[name]; marg_update(i, v, sm)
        P = (torch.fft.fft2(v[:, PL] * (sm[:, PL].float() if per_lead else mask)).abs() ** 2).sum(0).double().view(len(PL), -1)
        for li in range(len(PL)): psd[i, li].index_add_(0, rid, P[li])
    for i, name in enumerate(MAPV):
        for li, l in enumerate(PL):
            for k in range(K):
                pb = V[name][:, l] >= thr_t[k]; ob = y[:, l] >= thr_t[k]
                if per_lead: pb = pb & sm[:, l]; ob = ob & sm[:, l]
                cmap_[i, li, k, 0] += (pb & ob).sum(0); cmap_[i, li, k, 1] += (~pb & ob).sum(0); cmap_[i, li, k, 2] += (pb & ~ob).sum(0)
    allf = torch.cat([f[:, N_IN - 1: N_IN], y], 1)
    if per_lead: fm = torch.cat([mb.expand(B, 1, -1, -1), sm], 1); den = fm.sum((2, 3)).float().clamp_min(1)    # targets: share of the valid pixels
    else: fm, den = mb, npx
    for k in range(K): frac[b0: b0 + B, :, k] = ((allf >= thr_t[k]) & fm).sum((2, 3)).float() / den
    b0 += B
    if (b0 // B) % 50 == 0: print(f"  test {b0}/{len(test)} ({time.time()-t1:.0f}s)", flush=True)
print(f"test pass: {len(test)} sequences on {D} days ({time.time()-t1:.0f}s)", flush=True)

res = {}
for v in VARS:
    r = acc[v].result(); r.update(start=test, day=seq_day, t0=tsec[test]); res[v] = r
    np.savez_compressed(OUT / f"{A.ds}__{v}.npz", **r)
np.savez_compressed(OUT / f"{A.ds}__hist.npz", te_pT=te_pT.h.cpu().numpy().astype(np.uint32), te_p1=te_p1.h.cpu().numpy().astype(np.uint32),
                    te_r=te_r.h.cpu().numpy().astype(np.uint32), te_rq=te_rq.h.cpu().numpy().astype(np.uint32), te_rp=te_rp.h.cpu().numpy().astype(np.uint32),
                    ho_pT=ho_pT.h[0].cpu().numpy(), ho_p1=ho_p1.h[0].cpu().numpy(), ho_r=ho_r.h[0].cpu().numpy(), ho_rq=ho_rq.h[0].cpu().numpy(), ho_rp=ho_rp.h[0].cpu().numpy(),
                    days=udays, seq_day=seq_day, start=test, t0=tsec[test], thr=np.array(S.thr), RW=RW, NR=NR, NP=NP,
                    joint=joint.cpu().numpy(), CR=CR, CP=CP, marg=marg.cpu().numpy(), marg_names=np.array(MARG), psd=(psd / kcount).cpu().numpy(), psd_leads=np.array(PL), n_seq=len(test),
                    cmap=cmap_.cpu().numpy().astype(np.float32), cmap_names=np.array(MAPV), frac=frac.cpu().numpy(), mask=mask_np,
                    pstar_saved=pstar_saved, p_b1=p_b1, p_fine=p_fine, pstar_1=pstar_1, pstar_T_refit=pstar_T, vcsi_T=vcsi_T, vcsi_1=vcsi_1,
                    pq1=pq1, oq1=oq1, pqp=pqp, oqp=oqp, pqT_refit=pqT, oqT_refit=oqT, n_hold=len(va))

# ----------------------------------------------------------------------------- reproduction check against the stored project scores
jc = [list(S.thr_score).index(t) for t in S.thr]
print("\nvariant        " + "  ".join(f"CSI{t:g}@30/60/120" for t in S.thr) + "   MAE@60  bias@60")
for v in VARS:
    s = summarize(res[v]); print(f"{v:14s} " + "  ".join("/".join(f"{s['csi'][l, j]:.3f}" for l in (2, 5, 11)) for j in jc) + f"   {s['mae'][5]:.3f}   " + "/".join(f"{s['bias'][5, j]:.2f}" for j in jc))
print("\nreproduction of stored score files (max |delta CSI| over all leads and scored thresholds; delta MAE@60):")
for v, name in (("plain", "unet"), ("reg", OURS), ("reg_tta", f"{OURS}__tta"), ("comp", f"{OURS}__cls_qm_tta")):
    ref = dict(np.load(SC / f"{name}.npz")); a, b = summarize(res[v]), summarize(ref)
    same = np.array_equal(ref["start"], test)
    print(f"  {v:8s} vs {name:28s}: same sequences {same}; max|dCSI| {np.abs(a['csi'] - b['csi']).max():.5f}; dMAE {abs(a['mae'][5] - b['mae'][5]):.5f}; identical counts {bool(np.array_equal(res[v]['counts'], ref['counts']))}")

# ============================================================================= 3. case studies
s_comp = res["comp"]["counts"]; jm = jc[min(1, K - 1)]; n_obs = s_comp[:, 5, jm, 0] + s_comp[:, 5, jm, 1]
cand = np.flatnonzero(n_obs >= 0.01 * npx); csi_seq = s_comp[cand, 5, jm, 0] / np.maximum(s_comp[cand, 5, jm].sum(-1), 1)
order = cand[np.argsort(csi_seq)]; picks = {f"p{q}": int(test[order[int(round(q / 100 * (len(order) - 1)))]]) for q in (10, 25, 50, 75, 90)} if len(order) else {}
for stamp in [c for c in A.cases.split(",") if c]:
    pos = np.flatnonzero(sub["t"].to_numpy() == np.datetime64(pd.to_datetime(stamp, format="%Y%m%d%H%M")))
    if len(pos): picks[f"t{stamp}"] = int(pos[0]) - (N_IN - 1)
print(f"\ncase candidates: {len(cand)} test sequences with >= 1 % of the usable area at or above {S.thr[min(1, K - 1)]:g} at +60 min; picks {picks}")
case = {}
for name, s in picks.items():
    f = torch.from_numpy(np.ascontiguousarray(ds.decode(frames[s: s + N_IN + N_OUT])))[None].to(dev); o, V = fields(f)
    case[name] = dict(t=str(sub["t"].iloc[s + N_IN - 1]), start=s, in_test=bool(s in set(test.tolist())), x=f[0, :N_IN].cpu().numpy().astype(np.float16), y=f[0, N_IN:].cpu().numpy().astype(np.float16),
                      prob=o["pT"][0].cpu().numpy().astype(np.float16), **{k: V[k][0].cpu().numpy().astype(np.float16) for k in ("plain", "reg_tta", "reg_qm_tta", "comp", "comp_b1")})
    print(f"  {name}: last input frame {case[name]['t']} (start {s}, in test set {case[name]['in_test']})")
np.savez_compressed(OUT / f"{A.ds}__cases.npz", **{f"{n}__{k}": v for n, c in case.items() for k, v in c.items()}, mask=mask_np, thr=np.array(S.thr))
print(f"\nDONE {A.ds} in {(time.time()-t_start)/60:.1f} min -> {OUT}", flush=True)
