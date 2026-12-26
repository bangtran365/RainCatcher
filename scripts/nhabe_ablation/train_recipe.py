"""Nha Be, recipe ablation: trainer with the recipe options of Table X of the paper (augmentation, epochs, loss, input frames,
network width, the 2022 days). Same protocol as train_baselines.py unless a flag says otherwise:
train 2020-21 (wet filter + 20 % dry), select on 2022 every 5th sequence (CSI20 mean), seed 0, effective batch 16,
AdamW 2e-4 wd 1e-4 one-cycle, bf16, grad-clip 1. Output: results/imp/<tag>/{best.pt,last.pt,history.csv,meta.json}.

usage: python scripts/nhabe_ablation/train_recipe.py --tag unet_aug --model unet [--epochs 8] [--mb 16] [--aug] [--loss base|csi|w16]
         [--lam 100] [--n_in 4] [--seed 0] [--init results/cmp/unet/best.pt] [--lr 2e-4] [--ch 64,128,256,512,512]
         [--train2022] [--compile] [--max_steps N]
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import argparse, time, json, numpy as np, pandas as pd, torch
from raincatcher.nhabe import build_index, split_starts, sequence_starts, load_year, make_mask, consecutive_runs, TRAIN_YEARS, VAL_YEAR
from raincatcher.unet import norm, denorm, UNet
from raincatcher.backbones import build
from raincatcher.utils import inputs_for, dihedral, GpuAcc, make_loss, N_IN_REF

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True); ap.add_argument("--model", default="unet"); ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--mb", type=int, default=16); ap.add_argument("--aug", action="store_true"); ap.add_argument("--loss", default="base")
ap.add_argument("--lam", type=float, default=100.0); ap.add_argument("--n_in", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--init", default=None); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--ch", default=None)
ap.add_argument("--train2022", action="store_true"); ap.add_argument("--compile", action="store_true"); ap.add_argument("--max_steps", type=int, default=0)
ap.add_argument("--pct_start", type=float, default=0.05)
A = ap.parse_args()
N_IN, N_OUT, MB = A.n_in, 12, A.mb; ACC = 16 // MB
torch.manual_seed(A.seed); np.random.seed(A.seed); dev = "cuda"
out = pathlib.Path("results/imp") / A.tag; out.mkdir(parents=True, exist_ok=True)

t0 = time.time(); idx = build_index()
subs, arrs = zip(*[load_year(y, idx) for y in (*TRAIN_YEARS, VAL_YEAR)])
index = pd.concat(subs, ignore_index=True); frames = np.concatenate(arrs); del arrs
run = consecutive_runs(index); year = index["t"].dt.year.to_numpy()
sp = split_starts(index, N_IN_REF, N_OUT); va = sp["val"]
# training starts for this n_in: inputs s..s+n_in-1, targets s+n_in..s+n_in+11
tr_all = sequence_starts(index, N_IN, N_OUT); tr = tr_all[np.isin(year[tr_all], TRAIN_YEARS)]
if A.train2022:
    # day-level split of 2022: every 5th of the days with data -> validation, other days -> training (note: changes the val set)
    day = index["t"].dt.normalize().to_numpy(); days22 = np.unique(day[year == 2022]); vdays = set(days22[::5])
    isval = np.array([d in vdays for d in day])
    va = sequence_starts(index, N_IN_REF, N_OUT); va = va[(year[va] == 2022) & isval[va]][::2]
    tr22 = tr_all[(year[tr_all] == 2022) & ~isval[tr_all] & ~isval[tr_all + N_IN + N_OUT - 1]]
    tr = np.concatenate([tr, tr22])
mask_np = make_mask(); mask = torch.from_numpy(mask_np).to(dev)[None, None].float()
wet = (frames[tr + N_IN - 1][:, mask_np] >= 20).mean(1) >= 0.005
tr = tr[wet | (np.random.rand(len(tr)) < 0.2)]
print(f"{A.tag}: loaded {len(frames)} frames {time.time()-t0:.0f}s; train {len(tr)} val {len(va)}; n_in {N_IN} micro-batch {MB} x {ACC}; {vars(A)}", flush=True)

class TrainDS(torch.utils.data.Dataset):
    def __init__(self, s): self.s = s
    def __len__(self): return len(self.s)
    def __getitem__(self, i): return torch.from_numpy(frames[self.s[i]: self.s[i] + N_IN + N_OUT])
class ValDS(torch.utils.data.Dataset):
    def __len__(self): return len(va)
    def __getitem__(self, i):
        s = va[i]; x = inputs_for(frames, run, [s], N_IN)[0]; y = frames[s + N_IN_REF: s + N_IN_REF + N_OUT]
        return torch.from_numpy(np.concatenate([x, y]))
dl = torch.utils.data.DataLoader(TrainDS(tr), batch_size=MB, shuffle=True, num_workers=6, pin_memory=True, drop_last=True, persistent_workers=True)
vdl = torch.utils.data.DataLoader(ValDS(), batch_size=16, shuffle=False, num_workers=4, pin_memory=True)

if A.model == "unet" and A.ch:
    model = UNet(N_IN, N_OUT, ch=tuple(int(c) for c in A.ch.split(","))).to(dev)
else:
    model = build(A.model, N_IN, N_OUT).to(dev)
if A.init:
    model.load_state_dict(torch.load(A.init, map_location=dev)); print(f"init from {A.init}", flush=True)
n_par = sum(p.numel() for p in model.parameters()) / 1e6; print(f"params {n_par:.1f}M", flush=True)
fwd = torch.compile(model) if A.compile else model
opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=1e-4)
steps = A.epochs * (len(dl) // ACC)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=A.lr, total_steps=steps, pct_start=A.pct_start)
loss_fn = make_loss(A.loss, A.lam)

def evaluate():
    model.eval(); acc = GpuAcc(N_OUT, dev=dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for b in vdl:
            b = b.to(dev, non_blocking=True)
            p = denorm(fwd(norm(b[:, :N_IN]), mask).float()); acc.update(p, b[:, N_IN:], mask)
    model.train(); return acc.table()

best, hist, step, micro = -1, [], 0, 0
for ep in range(A.epochs):
    t1 = time.time(); tot = n = 0
    for b in dl:
        b = b.to(dev, non_blocking=True); m = mask
        if A.aug:
            k, fl = int(np.random.randint(4)), bool(np.random.randint(2)); b = dihedral(b, k, fl); m = dihedral(mask, k, fl)
        x, y = norm(b[:, :N_IN]), norm(b[:, N_IN:])
        with torch.autocast("cuda", dtype=torch.bfloat16): p = fwd(x, m)
        loss = loss_fn(p.float(), y, m) / ACC; loss.backward(); micro += 1
        if micro % ACC == 0 and step < steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        tot += loss.item() * ACC; n += 1
        if n % (400 * ACC) == 0: print(f"  ep {ep} micro {n} loss {tot/n:.3f} {time.time()-t1:.0f}s", flush=True)
        if A.max_steps and step >= A.max_steps: break
    te = time.time(); df, mae = evaluate(); c20 = df[df.thr == 20].set_index("lead").csi; c30 = df[df.thr == 30].set_index("lead").csi; c40 = df[df.thr == 40].set_index("lead").csi
    rec = dict(epoch=ep, loss=tot / max(n, 1), csi20_mean=c20.mean(), csi20_l6=c20[6], csi20_l12=c20[12], csi30_mean=c30.mean(), csi40_l3=c40[3], mae_l6=mae.mae[5],
               train_s=te - t1, eval_s=time.time() - te)
    hist.append(rec); print(json.dumps({k: round(float(v), 4) for k, v in rec.items()}), flush=True)
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False); torch.save(model.state_dict(), out / "last.pt")
    if rec["csi20_mean"] > best:
        best = rec["csi20_mean"]; torch.save(model.state_dict(), out / "best.pt"); df.to_csv(out / "val_grid.csv", index=False)
    if A.max_steps and step >= A.max_steps: break
json.dump(dict(model=A.model, n_in=N_IN, tag=A.tag, params_M=n_par, epochs=A.epochs, best_val_csi20=best, train_seqs=int(len(tr)),
               val_seqs=int(len(va)), minutes=(time.time() - t0) / 60, args=vars(A)), open(out / "meta.json", "w"))
print(f"DONE {A.tag} best val csi20 {best:.4f} in {(time.time()-t0)/60:.0f} min", flush=True)
