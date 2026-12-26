"""Nha Be, plain recipe: evaluate a network of train_baselines.py on the common TEST set
-> results/cmp/<model>_grid.csv, _mae.csv, _gauge_pairs.parquet
usage: python scripts/nhabe_ablation/eval_baselines.py <model> [ckpt=best.pt]"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd, torch
from raincatcher.nhabe import build_index, split_starts, load_year, make_mask, gauge_matrix, dbz_to_rate, canon, GAUGE_PIXELS, TEST_YEAR
from raincatcher.unet import norm, denorm
from raincatcher.backbones import build
from raincatcher.contingency import Accumulator
import os
NAME = sys.argv[1]; CKPT = sys.argv[2] if len(sys.argv) > 2 else "best.pt"; N_IN, N_OUT = 4, 12; dev = "cuda"
SUB = int(os.environ.get("SUBSET", 1))
OUT = pathlib.Path("results/cmp" + (f"_sub{SUB}" if SUB > 1 else "")); OUT.mkdir(parents=True, exist_ok=True)
CKPT_DIR = pathlib.Path("results/cmp")
idx = build_index(); sub, frames = load_year(TEST_YEAR, idx); test = split_starts(sub)["test"][::SUB]
mask_np = make_mask(); mask = torch.from_numpy(mask_np).to(dev)[None, None].float()
gm = gauge_matrix(sub); st = [s for s, (r, c) in GAUGE_PIXELS.items() if mask_np[r, c]]; gobs = gm[st].to_numpy(); px = np.array([GAUGE_PIXELS[s] for s in st])
model = build(NAME, N_IN, N_OUT).to(dev); model.load_state_dict(torch.load(CKPT_DIR / NAME / CKPT, map_location=dev)); model.eval()
acc = Accumulator(N_OUT, [20, 30, 40]); rows = []; B = 8
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for b0 in range(0, len(test), B):
        s = test[b0:b0 + B]; x = torch.from_numpy(np.stack([frames[i:i + N_IN] for i in s])).to(dev)
        p = denorm(model(norm(x), mask).float()).cpu().numpy()
        for i, s0 in enumerate(s):
            pi = canon(p[i]); acc.update(pi, canon(frames[s0 + N_IN:s0 + N_IN + N_OUT]), mask_np); rate = dbz_to_rate(pi)
            for k in range(N_OUT):
                obs = gobs[s0 + N_IN + k]
                for j, (r, c) in enumerate(px):
                    if np.isfinite(obs[j]): rows.append((k + 1, st[j], float(rate[k, r-1:r+2, c-1:c+2].mean() / 6.0), float(obs[j])))
df, mae = acc.table(); df.to_csv(OUT / f"{NAME}_grid.csv", index=False); mae.to_csv(OUT / f"{NAME}_mae.csv", index=False)
pd.DataFrame(rows, columns=["lead", "station", "pred", "obs"]).to_parquet(OUT / f"{NAME}_gauge_pairs.parquet")
c20 = df[df.thr == 20].set_index("lead").csi; print(f"== {NAME}: CSI20 @30/60/120 = {c20[3]:.3f}/{c20[6]:.3f}/{c20[12]:.3f}  MAE@60 {mae.mae[5]:.2f}")
