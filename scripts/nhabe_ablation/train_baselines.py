"""Nha Be, plain recipe: train one network of raincatcher/backbones.py.
usage: python scripts/nhabe_ablation/train_baselines.py <model> [epochs=8] [micro_batch=16]

Identical for every model: train = 2020-21 sequences (wet filter + 20 % dry), val = 2022 every 5th (epoch selection on CSI20 mean),
test = 2023 every 4th (evaluated by eval_baselines.py). Effective batch 16 (micro-batch x accumulation), AdamW lr 2e-4 wd 1e-4,
one-cycle schedule, bf16 autocast, grad-clip 1, intensity-weighted masked MSE+MAE loss, seed 0.
Output: results/cmp/<model>/{best.pt, last.pt, history.csv, val_grid.csv, meta.json}.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import time, json, numpy as np, pandas as pd, torch
from raincatcher.nhabe import build_index, split_starts, load_year, make_mask, canon, TRAIN_YEARS, VAL_YEAR
from raincatcher.unet import norm, denorm
from raincatcher.backbones import build
from raincatcher.contingency import Accumulator

NAME = sys.argv[1]; EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
MB = int(sys.argv[3]) if len(sys.argv) > 3 else 16; ACC = 16 // MB
N_IN, N_OUT, LR = 4, 12, 2e-4
torch.manual_seed(0); np.random.seed(0); dev = "cuda"
out = pathlib.Path("results/cmp") / NAME; out.mkdir(parents=True, exist_ok=True)

t0 = time.time(); idx = build_index()
years = (*TRAIN_YEARS, VAL_YEAR)
subs, arrs = zip(*[load_year(y, idx) for y in years])
index = pd.concat(subs, ignore_index=True); frames = np.concatenate(arrs); del arrs
sp = split_starts(index, N_IN, N_OUT); tr, va = sp["train"], sp["val"]
mask_np = make_mask(); mask = torch.from_numpy(mask_np).to(dev)[None, None].float()
wet = (frames[tr + N_IN - 1][:, mask_np] >= 20).mean(1) >= 0.005
tr = tr[wet | (np.random.rand(len(tr)) < 0.2)]
print(f"{NAME}: loaded {len(frames)} frames {time.time()-t0:.0f}s; train {len(tr)} val {len(va)}; micro-batch {MB} x {ACC}", flush=True)

class DS(torch.utils.data.Dataset):
    def __init__(self, s): self.s = s
    def __len__(self): return len(self.s)
    def __getitem__(self, i): return torch.from_numpy(frames[self.s[i]: self.s[i] + N_IN + N_OUT])
dl = torch.utils.data.DataLoader(DS(tr), batch_size=MB, shuffle=True, num_workers=6, pin_memory=True, drop_last=True, persistent_workers=True)
vdl = torch.utils.data.DataLoader(DS(va), batch_size=MB, shuffle=False, num_workers=4, pin_memory=True)

model = build(NAME, N_IN, N_OUT).to(dev)
n_par = sum(p.numel() for p in model.parameters()) / 1e6; print(f"params {n_par:.1f}M", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
steps = EPOCHS * (len(dl) // ACC)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05)

def loss_fn(pred, target):
    w = (1.0 + 4.0 * target) * mask
    return (w * ((pred - target) ** 2 + 0.5 * (pred - target).abs())).sum() / (w.sum() * pred.shape[1] / mask.sum() + 1e-6)

def evaluate():
    model.eval(); acc = Accumulator(N_OUT, [20, 30, 40])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for b in vdl:
            b = b.to(dev, non_blocking=True)
            p = denorm(model(norm(b[:, :N_IN]), mask).float()).cpu().numpy()
            for pi, yi in zip(p, b[:, N_IN:].cpu().numpy()): acc.update(canon(pi), canon(yi), mask_np)
    model.train(); return acc.table()

best, hist, step, micro = -1, [], 0, 0
for ep in range(EPOCHS):
    t1 = time.time(); tot = n = 0
    for b in dl:
        b = b.to(dev, non_blocking=True); x, y = norm(b[:, :N_IN]), norm(b[:, N_IN:])
        with torch.autocast("cuda", dtype=torch.bfloat16): p = model(x, mask)
        loss = loss_fn(p.float(), y) / ACC; loss.backward(); micro += 1
        if micro % ACC == 0 and step < steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        tot += loss.item() * ACC; n += 1
        if n % (400 * ACC) == 0: print(f"  ep {ep} micro {n} loss {tot/n:.3f} {time.time()-t1:.0f}s", flush=True)
    df, mae = evaluate(); c20 = df[df.thr == 20].set_index("lead").csi; c30 = df[df.thr == 30].set_index("lead").csi
    rec = dict(epoch=ep, loss=tot / n, csi20_mean=c20.mean(), csi20_l6=c20[6], csi20_l12=c20[12], csi30_mean=c30.mean(), mae_l6=mae.mae[5], time=time.time() - t1)
    hist.append(rec); print(json.dumps({k: round(float(v), 4) for k, v in rec.items()}), flush=True)
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False); torch.save(model.state_dict(), out / "last.pt")
    if rec["csi20_mean"] > best:
        best = rec["csi20_mean"]; torch.save(model.state_dict(), out / "best.pt"); df.to_csv(out / "val_grid.csv", index=False)
json.dump(dict(model=NAME, params_M=n_par, epochs=EPOCHS, best_val_csi20=best, train_seqs=int(len(tr)), minutes=(time.time()-t0)/60), open(out / "meta.json", "w"))
print(f"DONE {NAME} best val csi20 {best:.4f} in {(time.time()-t0)/60:.0f} min", flush=True)
