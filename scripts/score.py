"""Score trained networks: per-sequence verification (raincatcher.verification) on the common TEST set of a dataset.
Members: results/<ds>/<tag> (train.py) or, for nhabe, the checkpoints of scripts/nhabe_ablation in results/v3 | results/imp | results/cmp.
Options: --tta (8 dihedral), --calib (quantile mapping fitted on the validation set), --cls (composite decoding with
CSI-optimal p* fitted on the validation set). Probabilities of the classifier heads are always scored when present.
Outputs results/<ds>/score/<name>.npz (+ .json meta; nhabe: _gauge_pairs.parquet).  env: CONFIRM=1 (untouched set), SUBSET=k.

usage: python scripts/score.py --ds taasrad --name raincatcher --members raincatcher --tta --calib --cls     # RainCatcher
       python scripts/score.py --ds taasrad --name unet --members unet                                       # a raw output
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import argparse, os, json, time, numpy as np, pandas as pd, torch, torch.nn as nn
from raincatcher.datasets import Dataset, N_IN, N_OUT, valid_tensor, score_mask
from raincatcher.unet import denorm
from raincatcher.utils import fit_qm
from raincatcher.backbones import build as build_backbone
from raincatcher.core import Cfg, build_model, time_features, flow_for, build_inputs, predict_fields, PStarAcc, compose
from raincatcher.verification import SeqAcc

ap = argparse.ArgumentParser(); ap.add_argument("--ds", default="nhabe"); ap.add_argument("--name", required=True); ap.add_argument("--members", required=True)
for f in ("tta", "calib", "cls"): ap.add_argument(f"--{f}", action="store_true")
ap.add_argument("--weights", default=None); ap.add_argument("--gpu_frac", type=float, default=0.8); A = ap.parse_args(); dev = "cuda"
torch.cuda.set_per_process_memory_fraction(A.gpu_frac); torch.set_num_threads(max(4, os.cpu_count() * 3 // 10))
SUB = int(os.environ.get("SUBSET", 1)); CONFIRM = bool(os.environ.get("CONFIRM"))
t0 = time.time()


class SingleHead(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return dict(reg=self.m(x[:, :N_IN], x[:, N_IN:N_IN + 1]), cls=None)


roots = [pathlib.Path("results") / A.ds] + ([pathlib.Path("results/v3"), pathlib.Path("results/imp"), pathlib.Path("results/cmp")] if A.ds == "nhabe" else [])
members, years = [], None
for tag in A.members.split(","):
    for root in (r / tag for r in roots):
        if (root / "best.pt").exists(): break
    else: raise FileNotFoundError(tag)
    meta = json.load(open(root / "meta.json")); sd = torch.load(root / "best.pt", map_location=dev)
    if "cfg" in meta:
        cfg = Cfg.from_dict(meta["cfg"]); m = build_model(cfg)
    else:  # checkpoints of scripts/nhabe_ablation without a run configuration (regression head only)
        name = meta.get("model", "unet"); assert int(meta.get("n_in", 4)) == N_IN, f"single-head member {tag} must use 4 input frames"
        ch = (meta.get("args") or {}).get("ch"); cfg = Cfg(arch=name)
        m = SingleHead(build_backbone(name, N_IN, N_OUT) if not ch else build_backbone(name, N_IN, N_OUT).__class__(N_IN, N_OUT, ch=tuple(int(c) for c in ch.split(","))))
        sd = {"m." + k: v for k, v in sd.items()}
    y = {k: meta[k] for k in ("train_years", "hold_year", "test_year") if k in meta}
    if y: assert years is None or years == y, "members trained on different year splits"; years = y
    m.load_state_dict(sd); m.to(dev).eval(); members.append((tag, cfg, m)); print(f"loaded {tag}: {cfg} from {root}", flush=True)
ds = Dataset(A.ds, **(years or {})); S = ds.spec
W = np.array([float(w) for w in A.weights.split(",")]) if A.weights else np.ones(len(members)); W = torch.tensor(W / W.sum(), device=dev, dtype=torch.float32)
need_flow = any(c.adv for _, c, _ in members); has_cls = all(c.cls for _, c, _ in members)
if A.cls: assert has_cls, "--cls needs every member to have the classification head"
for _, c, _ in members: assert tuple(c.thr) == tuple(S.thr) or not c.cls, f"member thresholds {c.thr} != dataset {S.thr}"
n_par = sum(sum(p.numel() for p in m.parameters()) for _, _, m in members) / 1e6
index = ds.index(); mask_np = ds.mask(); mask = torch.from_numpy(mask_np).to(dev)[None, None].float()
OUT = ds.results_dir() / ("score_confirm" if CONFIRM else "score"); OUT.mkdir(exist_ok=True)


class DS(torch.utils.data.Dataset):
    def __init__(self, frames, starts, tf, sub): self.f, self.s, self.tf, self.sub = frames, starts, tf, sub
    def __len__(self): return len(self.s)
    def __getitem__(self, i):
        s = self.s[i]; f = ds.decode(self.f[s: s + N_IN + N_OUT])
        flow = flow_for(f[:N_IN]) if need_flow else np.zeros((2, 1, 1), np.float32)
        return torch.from_numpy(np.ascontiguousarray(f)), torch.from_numpy(flow), torch.from_numpy(self.tf[s + N_IN - 1]), valid_tensor(ds.target_valid(self.sub, s))


def loader(frames, starts, tf, sub, B=8):
    return torch.utils.data.DataLoader(DS(frames, starts, tf, sub), batch_size=B, shuffle=False, num_workers=8, pin_memory=True)


def predict(f, fl, tf):
    """-> reg field (B,12,H,W) ensemble mean, prob (B,n_cls,12,H,W) ensemble mean or None."""
    regs, probs = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for (tag, cfg, m), w in zip(members, W):
            x = build_inputs(f[:, :N_IN], mask, cfg, fl, tf); r, p = predict_fields(m, x, A.tta, cfg)
            regs.append(w * denorm(r, S.vmax))
            if p is not None: probs.append(w * p)
    return sum(regs), (sum(probs) if probs and has_cls else None)


def qm_apply(x, pq, oq):
    i = torch.searchsorted(pq, x.reshape(-1).contiguous()).clamp(1, len(pq) - 1); x0, x1 = pq[i - 1], pq[i]; y0, y1 = oq[i - 1], oq[i]
    y = y0 + (y1 - y0) * (x.reshape(-1) - x0) / (x1 - x0 + 1e-6)
    y = torch.where(x.reshape(-1) < pq[0], torch.zeros_like(y), torch.where(x.reshape(-1) > pq[-1], oq[-1].expand_as(y), y))
    return y.view_as(x)


def tfeats(sub):
    return np.stack([time_features(t) for t in sub["t"]]) if any(c.tod for _, c, _ in members) else np.zeros((len(sub), 4), np.float32)


qm, pstar = None, None
if A.calib or A.cls:
    vsub, vframes = ds.frames((S.hold_year,), index); va = ds.val_split(vsub); vtf = tfeats(vsub)
    sl = (slice(None, None, 5), slice(None, None, 5)); msub = mask_np[sl]; pv, ov = [[] for _ in range(N_OUT)], [[] for _ in range(N_OUT)]; pacc = PStarAcc(dev, S.thr)
    for f, fl, tf, vv in loader(vframes, va, vtf, vsub):
        f, fl, tf = f.to(dev), fl.to(dev), tf.to(dev); r, p = predict(f, fl, tf); y = f[:, N_IN:]; sm = score_mask(mask, vv)
        if A.cls: pacc.update(p, y, sm)
        if A.calib:
            rc = torch.where(r < S.floor, 0.0, r)[:, :, sl[0], sl[1]].cpu().numpy(); yc = torch.where(y < S.floor, 0.0, y)[:, :, sl[0], sl[1]].cpu().numpy()
            ms = sm.expand(len(f), N_OUT, -1, -1)[:, :, sl[0], sl[1]].cpu().numpy()      # = msub per window and lead under the old rule
            for k in range(N_OUT): pv[k].append(rc[:, k][ms[:, k]]); ov[k].append(yc[:, k][ms[:, k]])
    if A.calib:
        fits = [fit_qm(np.concatenate(pv[k]), np.concatenate(ov[k])) for k in range(N_OUT)]
        qm = [(torch.tensor(a, device=dev), torch.tensor(b, device=dev)) for a, b in fits]
        np.savez(OUT / f"{A.name}_calib.npz", pq=np.stack([a for a, _ in fits]), oq=np.stack([b for _, b in fits]))
    if A.cls:
        pstar, vcsi = pacc.best(); np.save(OUT / f"{A.name}_pstar.npy", pstar)
        print("p* (lead 3/6/12):", {t: pstar[j, [2, 5, 11]].tolist() for j, t in enumerate(S.thr)}, "val CSI", vcsi[:, [2, 5, 11]].round(3).tolist(), flush=True)
    del vframes; print(f"fitted on {len(va)} hold-out cases ({time.time()-t0:.0f}s)", flush=True)

sub, frames = ds.frames((S.test_year,), index); test = ds.test_split(sub, confirm=CONFIRM, subset=SUB); ttf = tfeats(sub)
day = sub["day"].to_numpy(); tsec = (sub["t"] - pd.Timestamp("2000-01-01")).dt.total_seconds().to_numpy()
acc = SeqAcc(N_OUT, S.thr_score, prob_thr=(S.thr if has_cls else ()), floor=S.floor, dev=dev)
gauge = A.ds == "nhabe"
if gauge:
    from raincatcher.nhabe import gauge_matrix, dbz_to_rate, GAUGE_PIXELS
    gm = gauge_matrix(sub); st = [s for s, (r, c) in GAUGE_PIXELS.items() if mask_np[r, c]]; gobs = gm[st].to_numpy(); px = np.array([GAUGE_PIXELS[s] for s in st]); rows = []
b0 = 0; t_inf = 0.0
for f, fl, tf, vv in loader(frames, test, ttf, sub):
    f, fl, tf = f.to(dev), fl.to(dev), tf.to(dev); torch.cuda.synchronize(); t1 = time.time(); r, p = predict(f, fl, tf)
    if qm is not None:  # the mapping was fitted on floored predictions, so floor before applying it
        r = torch.where(r < S.floor, 0.0, r); r = torch.stack([qm_apply(r[:, k], *qm[k]) for k in range(N_OUT)], 1)
    if pstar is not None: r = compose(r, p, pstar, S.thr)
    torch.cuda.synchronize(); t_inf += time.time() - t1
    r = torch.where(r < S.floor, 0.0, r); acc.update(r, f[:, N_IN:], score_mask(mask, vv), prob=p)
    if gauge:
        rate = dbz_to_rate(r.cpu().numpy())
        for i in range(len(f)):
            s0 = test[b0 + i]
            for k in range(N_OUT):
                obs = gobs[s0 + N_IN + k]
                for j, (rr, cc) in enumerate(px):
                    if np.isfinite(obs[j]): rows.append((k + 1, st[j], float(rate[i, k, rr-1:rr+2, cc-1:cc+2].mean() / 6.0), float(obs[j])))
    b0 += len(f)
res = acc.result(); res.update(start=test, day=day[test + N_IN], t0=tsec[test])
np.savez_compressed(OUT / f"{A.name}.npz", **res)
if gauge: pd.DataFrame(rows, columns=["lead", "station", "pred", "obs"]).to_parquet(OUT / f"{A.name}_gauge_pairs.parquet")
json.dump(dict(name=A.name, ds=A.ds, members=A.members, tta=A.tta, calib=A.calib, cls=A.cls, params_M=n_par, n_test=int(len(test)), confirm=CONFIRM, subset=SUB,
               sec_per_seq=t_inf / len(test), minutes=(time.time() - t0) / 60, **ds.years_dict()), open(OUT / f"{A.name}.json", "w"))
from raincatcher.verification import summarize
s = summarize(res); j = [list(S.thr_score).index(t) for t in S.thr[:3]]
print(f"== {A.name}: CSI{S.thr[0]:g} @30/60/120 = {s['csi'][2, j[0]]:.3f}/{s['csi'][5, j[0]]:.3f}/{s['csi'][11, j[0]]:.3f}  CSI{S.thr[1]:g} {s['csi'][2, j[1]]:.3f}/{s['csi'][5, j[1]]:.3f}/{s['csi'][11, j[1]]:.3f}  "
      f"CSI{S.thr[2]:g} @30/60 {s['csi'][2, j[2]]:.3f}/{s['csi'][5, j[2]]:.3f}  MAE@60 {s['mae'][5]:.2f}  FSS{S.thr[0]:g}@60,9px {s['fss'][5, j[0], 3]:.3f}  "
      f"{'Brier@60 ' + '/'.join(f'{b:.4f}' for b in s['brier'][:, 5]) + '  ' if 'brier' in s else ''}n={len(test)} {t_inf/len(test)*1e3:.0f} ms/seq ({(time.time()-t0)/60:.1f} min)", flush=True)
