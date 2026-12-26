"""Nha Be, design ablation: evaluate checkpoints of train_design.py (single or ensemble) on the common TEST set.
Options: --tta (8 dihedral transforms), --calib (quantile mapping fitted on the day-level 2022 hold-out),
--cls (composite decoding with CSI-optimal probability thresholds fitted on the same hold-out).
Members: tags in results/v3/<tag> (meta.json with cfg) or single-head U-Nets in results/imp/<tag> | results/cmp/<tag>.
Outputs results/v3/<name>_grid.csv, _mae.csv, _gauge_pairs.parquet, <name>/eval_meta.json [calib.npz, pstar.npy].

usage: python scripts/nhabe_ablation/eval_design.py --name v3_adv__qm_tta --members v3_adv --tta --calib
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import argparse, os, json, time, numpy as np, pandas as pd, torch, torch.nn as nn
from raincatcher.nhabe import build_index, load_year, make_mask, gauge_matrix, dbz_to_rate, split_starts, GAUGE_PIXELS, TEST_YEAR, VAL_YEAR
from raincatcher.unet import denorm, UNet
from raincatcher.utils import GpuAcc, N_IN_REF, fit_qm
from raincatcher.core import Cfg, DualHeadUNet, holdout_split, time_features, flow_for, build_inputs, predict_fields, PStarAcc, compose, N_OUT

ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--members", required=True)
for f in ("tta", "calib", "cls"): ap.add_argument(f"--{f}", action="store_true")
ap.add_argument("--weights", default=None); A = ap.parse_args(); dev = "cuda"; SUB = int(os.environ.get("SUBSET", 1))
OUT = pathlib.Path("results/v3" + (f"_sub{SUB}" if SUB > 1 else "")); (OUT / A.name).mkdir(parents=True, exist_ok=True)
t0 = time.time(); idx = build_index(); mask_np = make_mask(); mask = torch.from_numpy(mask_np).to(dev)[None, None].float()


class SingleHead(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return dict(reg=self.m(x[:, :N_IN_REF], x[:, N_IN_REF:N_IN_REF + 1]), cls=None)


members = []
for tag in A.members.split(","):
    for root in (pathlib.Path("results/v3") / tag, pathlib.Path("results/imp") / tag, pathlib.Path("results/cmp") / tag):
        if (root / "best.pt").exists(): break
    else: raise FileNotFoundError(tag)
    meta = json.load(open(root / "meta.json")); sd = torch.load(root / "best.pt", map_location=dev)
    if "cfg" in meta:
        cfg = Cfg.from_dict(meta["cfg"]); m = DualHeadUNet(cfg)
    else:
        assert meta.get("model", "unet") == "unet" and int(meta.get("n_in", 4)) == 4, f"single-head member {tag} must be a 4-frame UNet"
        ch = (meta.get("args") or {}).get("ch"); cfg = Cfg(); m = SingleHead(UNet(4, N_OUT, ch=tuple(int(c) for c in ch.split(","))) if ch else UNet(4, N_OUT))
        sd = {"m." + k: v for k, v in sd.items()}
    m.load_state_dict(sd); m.to(dev).eval(); members.append((tag, cfg, m)); print(f"loaded {tag}: {cfg} from {root}", flush=True)
W = np.array([float(w) for w in A.weights.split(",")]) if A.weights else np.ones(len(members)); W = torch.tensor(W / W.sum(), device=dev, dtype=torch.float32)
need_flow = any(c.adv for _, c, _ in members); has_cls = all(c.cls for _, c, _ in members)
if A.cls: assert has_cls, "--cls needs every member to have the classification head"
n_par = sum(sum(p.numel() for p in m.parameters()) for _, _, m in members) / 1e6


class DS(torch.utils.data.Dataset):
    def __init__(self, frames, starts, tf): self.f, self.s, self.tf = frames, starts, tf
    def __len__(self): return len(self.s)
    def __getitem__(self, i):
        s = self.s[i]; f = self.f[s: s + N_IN_REF + N_OUT]
        flow = flow_for(f[:N_IN_REF]) if need_flow else np.zeros((2, 1, 1), np.float32)
        return torch.from_numpy(np.ascontiguousarray(f)), torch.from_numpy(flow), torch.from_numpy(self.tf[s + N_IN_REF - 1])


def loader(frames, starts, tf, B=8):
    return torch.utils.data.DataLoader(DS(frames, starts, tf), batch_size=B, shuffle=False, num_workers=12, pin_memory=True)


def predict(f, fl, tf):
    """-> reg dBZ (B,12,H,W) ensemble mean, prob (B,3,12,H,W) ensemble mean or None."""
    regs, probs = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for (tag, cfg, m), w in zip(members, W):
            x = build_inputs(f[:, :N_IN_REF], mask, cfg, fl, tf); r, p = predict_fields(m, x, A.tta, cfg)
            regs.append(w * denorm(r))
            if p is not None: probs.append(w * p)
    return sum(regs), (sum(probs) if probs and has_cls else None)


def qm_apply(x, pq, oq):
    """torch np.interp: x (B,H,W), pq/oq (Q,) increasing -> interpolated values, 0 below pq[0], oq[-1] above pq[-1]."""
    i = torch.searchsorted(pq, x.reshape(-1).contiguous()).clamp(1, len(pq) - 1); x0, x1 = pq[i - 1], pq[i]; y0, y1 = oq[i - 1], oq[i]
    y = y0 + (y1 - y0) * (x.reshape(-1) - x0) / (x1 - x0 + 1e-6)
    y = torch.where(x.reshape(-1) < pq[0], torch.zeros_like(y), torch.where(x.reshape(-1) > pq[-1], oq[-1].expand_as(y), y))
    return y.view_as(x)


qm, pstar = None, None
if A.calib or A.cls:
    vsub, vframes = load_year(VAL_YEAR, idx); vyear = vsub["t"].dt.year.to_numpy()
    va, _ = holdout_split(vsub, vyear); vtf = np.stack([time_features(t) for t in vsub["t"]])
    sl = (slice(None, None, 5), slice(None, None, 5)); msub = mask_np[sl]; pv, ov = [[] for _ in range(N_OUT)], [[] for _ in range(N_OUT)]; pacc = PStarAcc(dev)
    for f, fl, tf in loader(vframes, va, vtf):
        f, fl, tf = f.to(dev), fl.to(dev), tf.to(dev); r, p = predict(f, fl, tf); y = f[:, N_IN_REF:]
        if A.cls: pacc.update(p, y, mask)
        if A.calib:
            rc = torch.where(r < 10, 0.0, r)[:, :, sl[0], sl[1]].cpu().numpy(); yc = torch.where(y < 10, 0.0, y)[:, :, sl[0], sl[1]].cpu().numpy()
            for k in range(N_OUT): pv[k].append(rc[:, k][:, msub].ravel()); ov[k].append(yc[:, k][:, msub].ravel())
    if A.calib:
        fits = [fit_qm(np.concatenate(pv[k]), np.concatenate(ov[k])) for k in range(N_OUT)]
        qm = [(torch.tensor(a, device=dev), torch.tensor(b, device=dev)) for a, b in fits]
        np.savez(OUT / A.name / "calib.npz", pq=np.stack([a for a, _ in fits]), oq=np.stack([b for _, b in fits]))
    if A.cls:
        pstar, vcsi = pacc.best(); np.save(OUT / A.name / "pstar.npy", pstar)
        print("p* per threshold (lead 3/6/12):", {t: pstar[j, [2, 5, 11]].tolist() for j, t in enumerate((20, 30, 40))}, "val CSI", vcsi[:, [2, 5, 11]].round(3).tolist(), flush=True)
    del vframes; print(f"fitted on {len(va)} hold-out cases ({time.time()-t0:.0f}s)", flush=True)

sub, frames = load_year(TEST_YEAR, idx); test = split_starts(sub)["test"][::SUB]
if os.environ.get("CONFIRM"):  # untouched 2023 sequences (every 4th, offset 2): never used for any decision
    from raincatcher.nhabe import sequence_starts as _ss, TEST_STRIDE; test = _ss(sub, N_IN_REF, N_OUT)[2::TEST_STRIDE]; OUT = pathlib.Path("results/v3_confirm"); (OUT / A.name).mkdir(parents=True, exist_ok=True)
ttf = np.stack([time_features(t) for t in sub["t"]])
gm = gauge_matrix(sub); st = [s for s, (r, c) in GAUGE_PIXELS.items() if mask_np[r, c]]; gobs = gm[st].to_numpy(); px = np.array([GAUGE_PIXELS[s] for s in st])
acc = GpuAcc(N_OUT, dev=dev); rows = []; b0 = 0
for f, fl, tf in loader(frames, test, ttf):
    f, fl, tf = f.to(dev), fl.to(dev), tf.to(dev); r, p = predict(f, fl, tf)
    if qm is not None: r = torch.stack([qm_apply(r[:, k], *qm[k]) for k in range(N_OUT)], 1)
    if pstar is not None: r = compose(r, p, pstar)
    r = torch.where(r < 10, 0.0, r); acc.update(r, f[:, N_IN_REF:], mask)
    rate = dbz_to_rate(r.cpu().numpy())
    for i in range(len(f)):
        s0 = test[b0 + i]
        for k in range(N_OUT):
            obs = gobs[s0 + N_IN_REF + k]
            for j, (rr, cc) in enumerate(px):
                if np.isfinite(obs[j]): rows.append((k + 1, st[j], float(rate[i, k, rr-1:rr+2, cc-1:cc+2].mean() / 6.0), float(obs[j])))
    b0 += len(f)
df, mae = acc.table(); df.to_csv(OUT / f"{A.name}_grid.csv", index=False); mae.to_csv(OUT / f"{A.name}_mae.csv", index=False)
pd.DataFrame(rows, columns=["lead", "station", "pred", "obs"]).to_parquet(OUT / f"{A.name}_gauge_pairs.parquet")
json.dump(dict(name=A.name, members=A.members, tta=A.tta, calib=A.calib, cls=A.cls, params_M=n_par, n_test=int(len(test)), minutes=(time.time()-t0)/60), open(OUT / A.name / "eval_meta.json", "w"))
c20 = df[df.thr == 20].set_index("lead").csi; c30 = df[df.thr == 30].set_index("lead").csi; c40 = df[df.thr == 40].set_index("lead").csi
print(f"== {A.name}: CSI20 @30/60/120 = {c20[3]:.3f}/{c20[6]:.3f}/{c20[12]:.3f}  CSI30 {c30[3]:.3f}/{c30[6]:.3f}/{c30[12]:.3f}  CSI40 @30/60 {c40[3]:.3f}/{c40[6]:.3f}  MAE@60 {mae.mae[5]:.2f}  ({(time.time()-t0)/60:.1f} min)", flush=True)
