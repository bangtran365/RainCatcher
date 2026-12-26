"""Nha Be, design ablation: trainer for the U-Net variants of raincatcher/core.py (exceedance head, inputs, outputs, losses).
The options --ema 0.999 --cls --epochs 32 give the full recipe of scripts/train.py: that run (tag v3_cls_e32) is RainCatcher on Nha Be.
Always: train 2020-22 (2022 day-level hold-out as validation),
wet filter + 20 % dry, effective batch 16, AdamW one-cycle, bf16, grad-clip 1, per-sample dihedral augmentation.
Output: results/v3/<tag>/{best.pt (EMA if --ema), last.pt, history.csv, val_grid.csv, meta.json}.

usage: python scripts/nhabe_ablation/train_design.py --tag v3_adv --adv [--tod] [--cls] [--motion] [--residual] [--loss base|ms|csi|ms,csi]
         [--epochs 16] [--ema 0.999] [--lr 2e-4] [--seed 0] [--init ckpt] [--no_aug] [--pct_start 0.05] [--compile]
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import argparse, time, json, dataclasses, numpy as np, pandas as pd, torch
from raincatcher.nhabe import build_index, sequence_starts, load_year, make_mask, TRAIN_YEARS, VAL_YEAR
from raincatcher.unet import norm, denorm
from raincatcher.utils import GpuAcc, N_IN_REF
from raincatcher.core import Cfg, DualHeadUNet, EMA, holdout_split, time_features, flow_for, build_inputs, total_loss, N_OUT

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True); ap.add_argument("--epochs", type=int, default=16); ap.add_argument("--mb", type=int, default=16)
for f in ("adv", "tod", "cls", "motion", "residual", "no_aug", "compile"): ap.add_argument(f"--{f}", action="store_true")
ap.add_argument("--ch", default="64,128,256,512,512"); ap.add_argument("--loss", default="base"); ap.add_argument("--lam_cls", type=float, default=1000.0)
ap.add_argument("--lam_csi", type=float, default=100.0); ap.add_argument("--ema", type=float, default=0.0); ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--init", default=None); ap.add_argument("--pct_start", type=float, default=0.05)
ap.add_argument("--max_steps", type=int, default=0); ap.add_argument("--workers", type=int, default=12)
A = ap.parse_args()
cfg = Cfg(adv=A.adv or A.motion, tod=A.tod, cls=A.cls, motion=A.motion, residual=A.residual, ch=tuple(int(c) for c in A.ch.split(",")))
MB = A.mb; ACC = 16 // MB; torch.manual_seed(A.seed); np.random.seed(A.seed); dev = "cuda"
out = pathlib.Path("results/v3") / A.tag; out.mkdir(parents=True, exist_ok=True)

t0 = time.time(); idx = build_index()
subs, arrs = zip(*[load_year(y, idx) for y in (*TRAIN_YEARS, VAL_YEAR)])
index = pd.concat(subs, ignore_index=True); frames = np.concatenate(arrs); del arrs
year = index["t"].dt.year.to_numpy(); times = index["t"]
tfeat_all = np.stack([time_features(t) for t in times])  # (N,4) features of each frame
st = sequence_starts(index, N_IN_REF, N_OUT); tr = st[np.isin(year[st], TRAIN_YEARS)]
va, tr22 = holdout_split(index, year); tr = np.concatenate([tr, tr22]); va = va[::2]
mask_np = make_mask(); mask = torch.from_numpy(mask_np).to(dev)[None, None].float()
wet = (frames[tr + N_IN_REF - 1][:, mask_np] >= 20).mean(1) >= 0.005
tr = tr[wet | (np.random.rand(len(tr)) < 0.2)]
print(f"{A.tag}: loaded {len(frames)} frames {time.time()-t0:.0f}s; train {len(tr)} val {len(va)}; cfg {cfg}; {vars(A)}", flush=True)


class DS(torch.utils.data.Dataset):
    """-> frames (16,H,W) dBZ, mask (H,W) bool, flow (2,H,W) px, tfeat (4,). Per-sample dihedral when aug."""
    def __init__(self, s, aug): self.s = s; self.aug = aug
    def __len__(self): return len(self.s)
    def __getitem__(self, i):
        s = self.s[i]; f = frames[s: s + N_IN_REF + N_OUT]; m = mask_np
        if self.aug:
            k, fl = np.random.randint(4), np.random.randint(2)
            f = np.rot90(f, k, (1, 2)); m = np.rot90(m, k, (0, 1))
            if fl: f = f[:, :, ::-1]; m = m[:, ::-1]
            f = np.ascontiguousarray(f); m = np.ascontiguousarray(m)
        flow = flow_for(f[:N_IN_REF]) if cfg.adv else np.zeros((2, 1, 1), np.float32)
        return torch.from_numpy(f), torch.from_numpy(m), torch.from_numpy(flow), torch.from_numpy(tfeat_all[s + N_IN_REF - 1])


dl = torch.utils.data.DataLoader(DS(tr, not A.no_aug), batch_size=MB, shuffle=True, num_workers=A.workers, pin_memory=True, drop_last=True, persistent_workers=True)
vdl = torch.utils.data.DataLoader(DS(va, False), batch_size=16, shuffle=False, num_workers=max(4, A.workers // 2), pin_memory=True)

model = DualHeadUNet(cfg).to(dev)
if A.init:
    model.load_state_dict(torch.load(A.init, map_location=dev)); print(f"init from {A.init}", flush=True)
n_par = sum(p.numel() for p in model.parameters()) / 1e6; print(f"params {n_par:.1f}M in_ch {cfg.in_ch}", flush=True)
fwd = torch.compile(model) if A.compile else model
ema = EMA(model, A.ema) if A.ema > 0 else None
opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=1e-4)
steps = A.epochs * (len(dl) // ACC)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=A.lr, total_steps=steps, pct_start=A.pct_start)


def to_dev(b):
    f, m, fl, tf = [t.to(dev, non_blocking=True) for t in b]
    return f, m[:, None].float(), fl, tf


def evaluate():
    """Validation with the EMA weights if enabled (swap in, score, swap back)."""
    if ema is not None:
        cur = {k: v.clone() for k, v in model.state_dict().items()}; model.load_state_dict(ema.shadow)
    model.eval(); acc = GpuAcc(N_OUT, dev=dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for b in vdl:
            f, m, fl, tf = to_dev(b); x = build_inputs(f[:, :N_IN_REF], mask, cfg, fl, tf)
            p = denorm(fwd(x)["reg"].float()); acc.update(p, f[:, N_IN_REF:], mask)
    model.train()
    if ema is not None: model.load_state_dict(cur)
    return acc.table()


best, hist, step, micro = -1, [], 0, 0
for ep in range(A.epochs):
    t1 = time.time(); tot = n = 0
    for b in dl:
        f, m, fl, tf = to_dev(b)
        x = build_inputs(f[:, :N_IN_REF], m, cfg, fl, tf); y = norm(f[:, N_IN_REF:])
        with torch.autocast("cuda", dtype=torch.bfloat16): o = fwd(x)
        loss = total_loss(o, y, m, A.loss, A.lam_cls, A.lam_csi) / ACC; loss.backward(); micro += 1
        if micro % ACC == 0 and step < steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if ema is not None: ema.update(model)
        tot += loss.item() * ACC; n += 1
        if n % (400 * ACC) == 0: print(f"  ep {ep} micro {n} loss {tot/n:.3f} {time.time()-t1:.0f}s", flush=True)
        if A.max_steps and step >= A.max_steps: break
    te = time.time(); df, mae = evaluate(); c20 = df[df.thr == 20].set_index("lead").csi; c30 = df[df.thr == 30].set_index("lead").csi; c40 = df[df.thr == 40].set_index("lead").csi
    rec = dict(epoch=ep, loss=tot / max(n, 1), csi20_mean=c20.mean(), csi20_l6=c20[6], csi20_l12=c20[12], csi30_mean=c30.mean(), csi40_l3=c40[3], mae_l6=mae.mae[5],
               train_s=te - t1, eval_s=time.time() - te)
    hist.append(rec); print(json.dumps({k: round(float(v), 4) for k, v in rec.items()}), flush=True)
    sd = ema.state_dict() if ema is not None else model.state_dict()
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False); torch.save(sd, out / "last.pt")
    if rec["csi20_mean"] > best:
        best = rec["csi20_mean"]; torch.save(sd, out / "best.pt"); df.to_csv(out / "val_grid.csv", index=False)
    json.dump(dict(model="unet_v3", n_in=N_IN_REF, tag=A.tag, cfg=dataclasses.asdict(cfg), params_M=n_par, epochs=A.epochs, best_val_csi20=best,
                   train_seqs=int(len(tr)), val_seqs=int(len(va)), minutes=(time.time() - t0) / 60, args=vars(A)), open(out / "meta.json", "w"))
    if A.max_steps and step >= A.max_steps: break
print(f"DONE {A.tag} best val csi20 {best:.4f} in {(time.time()-t0)/60:.0f} min", flush=True)
