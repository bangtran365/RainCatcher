"""Train one network: any dataset (nhabe | sevir | taasrad), any backbone (unet | rainnet | smaat_unet | convlstm | predrnn | simvp | exprecast),
three recipes.
  full recipe (default): train years + non-validation hold-out days, per-sample dihedral augmentation, EMA 0.999,
      dual head (--cls), 32 epochs, effective batch 16, AdamW 2e-4 one-cycle, bf16, grad-clip 1.  --arch unet --cls is RainCatcher
  --plain: plain recipe of the baselines: train years only, no augmentation, no EMA, regression head only, 8 epochs
      (--r1 is the older spelling of this flag; the run records keep the key "r1")
  --native: the backbone's own published recipe (exPreCast: FACL loss, AdamW 1e-3 wd 0, 20 % warm-up + cosine, no clip, no EMA,
      no augmentation, regression head only), train years only, 32 epochs (its published budget is ~70 Nha Be epochs; 8 would starve it)
Output: results/<ds>/<tag>/{best.pt, last.pt, history.csv, val_grid.csv, meta.json}.
Resource cap: one GPU job at a time, <= 12 loader workers, 80 % of the GPU memory, nice 10.

usage: python scripts/train.py --ds taasrad --arch unet --tag raincatcher --cls --epochs 32 --compile
       python scripts/train.py --ds sevir --arch unet --tag unet --plain
       python scripts/train.py --ds nhabe --arch unet --tag loyo_2021 --cls --train_years 2020,2022,2023 --hold_year 2023 --test_year 2021
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import argparse, os, time, json, dataclasses, numpy as np, pandas as pd, torch
from raincatcher.datasets import Dataset, N_IN, N_OUT
from raincatcher.unet import norm, denorm
from raincatcher.utils import GpuAcc
from raincatcher.core import Cfg, build_model, EMA, time_features, flow_for, build_inputs, total_loss

ap = argparse.ArgumentParser()
ap.add_argument("--ds", default="nhabe"); ap.add_argument("--arch", default="unet"); ap.add_argument("--tag", required=True)
ap.add_argument("--epochs", type=int, default=32); ap.add_argument("--mb", type=int, default=16)
for f in ("adv", "tod", "cls", "no_aug", "compile", "native"): ap.add_argument(f"--{f}", action="store_true")
ap.add_argument("--plain", "--r1", dest="r1", action="store_true")     # the plain recipe; --r1 is the older spelling, and the run records keep the key r1
ap.add_argument("--ch", default="64,128,256,512,512"); ap.add_argument("--loss", default="base"); ap.add_argument("--lam_cls", type=float, default=1000.0)
ap.add_argument("--lam_csi", type=float, default=100.0); ap.add_argument("--ema", type=float, default=0.999); ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--init", default=None); ap.add_argument("--pct_start", type=float, default=0.05)
ap.add_argument("--max_steps", type=int, default=0); ap.add_argument("--workers", type=int, default=12)
ap.add_argument("--train_years", default=None); ap.add_argument("--hold_year", type=int, default=None); ap.add_argument("--test_year", type=int, default=None)
ap.add_argument("--gpu_frac", type=float, default=0.8)
A = ap.parse_args()
if A.r1: A.no_aug, A.ema, A.cls, A.epochs = True, 0.0, False, (8 if A.epochs == 32 else A.epochs)
if A.native:
    assert A.arch == "exprecast", "--native is defined for exprecast only"; assert not A.r1
    A.no_aug, A.ema, A.cls, A.loss = True, 0.0, False, "facl"; A.lr = 1e-3 if A.lr == 2e-4 else A.lr
if A.arch == "smaat_unet" and A.compile: A.compile = False; print("smaat_unet: torch.compile disabled (its BatchNorm layers produce NaN under compile + bf16)", flush=True)
ds = Dataset(A.ds, [int(y) for y in A.train_years.split(",")] if A.train_years else None, A.hold_year, A.test_year); S = ds.spec
cfg = Cfg(adv=A.adv, tod=A.tod, cls=A.cls, ch=tuple(int(c) for c in A.ch.split(",")), arch=A.arch, thr=tuple(S.thr), vmax=S.vmax)
MB = A.mb; ACC = 16 // MB; torch.manual_seed(A.seed); np.random.seed(A.seed); dev = "cuda"
torch.cuda.set_per_process_memory_fraction(A.gpu_frac); torch.set_num_threads(max(4, os.cpu_count() * 3 // 10))
out = ds.results_dir() / A.tag; out.mkdir(parents=True, exist_ok=True)

t0 = time.time(); index = ds.index()
sub, frames = ds.frames((*S.train_years, S.hold_year), index)
tr, va = ds.train_splits(sub); va = va[::2]
if A.r1 or A.native: tr = tr[np.isin(sub["year"].to_numpy()[tr], S.train_years)]   # hold-out year not used for training in the plain / native recipes
tfeat_all = np.stack([time_features(t) for t in sub["t"]]) if A.tod else np.zeros((len(sub), 4), np.float32)
mask_np = ds.mask(); mask = torch.from_numpy(mask_np).to(dev)[None, None].float()
wet = np.array([(ds.decode(frames[s + N_IN - 1])[mask_np] >= S.wet_thr).mean() >= 0.005 for s in tr])
tr = tr[wet | (np.random.rand(len(tr)) < 0.2)]
print(f"{A.tag} [{A.ds}/{A.arch}]: loaded {len(frames)} frames ({frames.dtype}) {time.time()-t0:.0f}s; train {len(tr)} val {len(va)}; years {ds.years_dict()}; cfg {cfg}; {vars(A)}", flush=True)


class DS(torch.utils.data.Dataset):
    """-> frames (16,H,W) float32 field units, mask (H,W) bool, flow (2,H,W) px, tfeat (4,). Per-sample dihedral when aug."""
    def __init__(self, s, aug): self.s = s; self.aug = aug
    def __len__(self): return len(self.s)
    def __getitem__(self, i):
        s = self.s[i]; f = ds.decode(frames[s: s + N_IN + N_OUT]); m = mask_np
        if self.aug:
            k, fl = np.random.randint(4), np.random.randint(2)
            f = np.rot90(f, k, (1, 2)); m = np.rot90(m, k, (0, 1))
            if fl: f = f[:, :, ::-1]; m = m[:, ::-1]
            f = np.ascontiguousarray(f); m = np.ascontiguousarray(m)
        flow = flow_for(f[:N_IN]) if cfg.adv else np.zeros((2, 1, 1), np.float32)
        return torch.from_numpy(f), torch.from_numpy(m), torch.from_numpy(flow), torch.from_numpy(tfeat_all[s + N_IN - 1])


sampler = torch.utils.data.RandomSampler(DS(tr, False), replacement=False, num_samples=min(S.epoch_size, len(tr))) if S.epoch_size else None
dl = torch.utils.data.DataLoader(DS(tr, not A.no_aug), batch_size=MB, shuffle=sampler is None, sampler=sampler, num_workers=A.workers, pin_memory=True, drop_last=True, persistent_workers=True)
vdl = torch.utils.data.DataLoader(DS(va, False), batch_size=MB, shuffle=False, num_workers=max(4, A.workers // 2), pin_memory=True)

model = build_model(cfg).to(dev)
if A.init:
    model.load_state_dict(torch.load(A.init, map_location=dev)); print(f"init from {A.init}", flush=True)
n_par = sum(p.numel() for p in model.parameters()) / 1e6; print(f"params {n_par:.1f}M in_ch {cfg.in_ch}", flush=True)
fwd = torch.compile(model) if A.compile else model
ema = EMA(model, A.ema) if A.ema > 0 else None
opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=0.0 if A.native else 1e-4)
steps = A.epochs * (len(dl) // ACC)
if A.native:   # exPreCast optim.py: linear warm-up over 20 % of the steps, then cosine to 1e-3 x lr
    wu = int(0.2 * steps)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(s / max(wu, 1), 1.0)),
                                                        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps - wu, eta_min=A.lr * 1e-3)], milestones=[wu])
else: sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=A.lr, total_steps=steps, pct_start=A.pct_start)
facl = None
if A.loss == "facl":
    from raincatcher.exprecast import FACL; facl = FACL(A.epochs * len(dl)).to(dev)   # one schedule step per micro-batch, as in their train.py


def to_dev(b):
    f, m, fl, tf = [t.to(dev, non_blocking=True) for t in b]
    return f, m[:, None].float(), fl, tf


BN = [mod for mod in model.modules() if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm)]
BN_RECAL = int(os.environ.get("BN_RECAL", 50))  # training batches used to re-estimate BatchNorm statistics for the EMA weights


def recalibrate_bn():
    """EMA-averaged weights do not match running statistics accumulated by the live weights (SmaAt-UNet's BatchNorm collapsed
    the hold-out CSI to 0 on 28 Oct). Re-estimate the running mean/var of the EMA weights on BN_RECAL training batches
    (cumulative average), then store them in the EMA shadow so the saved checkpoints carry consistent statistics."""
    for bn in BN: bn.reset_running_stats(); bn.momentum = None
    model.train()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i, b in enumerate(dl):
            if i >= BN_RECAL: break
            f, m, fl, tf = to_dev(b); model(build_inputs(f[:, :N_IN], m, cfg, fl, tf))
    for bn in BN: bn.momentum = 0.1
    for k, v in model.state_dict().items():
        if "running_mean" in k or "running_var" in k: ema.shadow[k].copy_(v.float())


def evaluate():
    if ema is not None:
        cur = {k: v.clone() for k, v in model.state_dict().items()}; model.load_state_dict(ema.shadow)
        if BN: recalibrate_bn()
    model.eval(); acc = GpuAcc(N_OUT, thresholds=S.thr[:3], dev=dev)  # GpuAcc floors at 10: harmless for VIL (lowest threshold 16)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for b in vdl:
            f, m, fl, tf = to_dev(b); x = build_inputs(f[:, :N_IN], mask, cfg, fl, tf)
            acc.update(denorm(fwd(x)["reg"].float(), S.vmax), f[:, N_IN:], mask)
    model.train()
    if ema is not None: model.load_state_dict(cur)
    return acc.table()


best, hist, step, micro = -1, [], 0, 0
for ep in range(A.epochs):
    t1 = time.time(); tot = n = 0
    for b in dl:
        f, m, fl, tf = to_dev(b)
        x = build_inputs(f[:, :N_IN], m, cfg, fl, tf); y = norm(f[:, N_IN:], S.vmax)
        with torch.autocast("cuda", dtype=torch.bfloat16): o = fwd(x)
        loss = (facl(o["reg"].float() * m, y * m) if facl is not None else total_loss(o, y, m, A.loss, A.lam_cls, A.lam_csi, cfg)) / ACC; loss.backward(); micro += 1
        if micro % ACC == 0 and step < steps:
            if not A.native: torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if ema is not None: ema.update(model)
        tot += loss.item() * ACC; n += 1
        if n % (int(os.environ.get("PRINT_EVERY", 400)) * ACC) == 0: print(f"  ep {ep} micro {n} loss {tot/n:.3f} last {loss.item() * ACC:.3f} {time.time()-t1:.0f}s", flush=True)
        if A.max_steps and step >= A.max_steps: break
    te = time.time(); df, mae = evaluate(); t_ = S.thr[:3]; c0 = df[df.thr == t_[0]].set_index("lead").csi; c1 = df[df.thr == t_[1]].set_index("lead").csi; c2 = df[df.thr == t_[2]].set_index("lead").csi
    rec = dict(epoch=ep, loss=tot / max(n, 1), csi20_mean=c0.mean(), csi20_l6=c0[6], csi20_l12=c0[12], csi30_mean=c1.mean(), csi40_l3=c2[3], mae_l6=mae.mae[5], train_s=te - t1, eval_s=time.time() - te)
    hist.append(rec); print(json.dumps({k: round(float(v), 4) for k, v in rec.items()}), flush=True)
    sd = ema.state_dict() if ema is not None else model.state_dict()
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False); torch.save(sd, out / "last.pt")
    if rec["csi20_mean"] > best:
        best = rec["csi20_mean"]; torch.save(sd, out / "best.pt"); df.to_csv(out / "val_grid.csv", index=False)
    json.dump(dict(model="unet_v3", ds=A.ds, n_in=N_IN, tag=A.tag, cfg=dataclasses.asdict(cfg), params_M=n_par, epochs=A.epochs, best_val_csi20=best, recipe="r1" if A.r1 else ("native" if A.native else "full"),
                   train_seqs=int(len(tr)), val_seqs=int(len(va)), minutes=(time.time() - t0) / 60, args=vars(A), **ds.years_dict()), open(out / "meta.json", "w"))
    if A.max_steps and step >= A.max_steps: break
print(f"DONE {A.tag} best val csi20 {best:.4f} in {(time.time()-t0)/60:.0f} min", flush=True)
