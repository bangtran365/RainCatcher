"""Nha Be, recipe ablation: evaluate a single checkpoint or an ensemble on the common TEST set, optionally with quantile-mapping calibration
fitted on the 2022 validation predictions. Outputs results/imp/<name>_grid.csv, _mae.csv, _gauge_pairs.parquet, <name>/meta.json.

usage: python scripts/nhabe_ablation/eval_recipe.py --name ens6_mean --members unet,rainnet,smaat_unet,convlstm,predrnn,simvp [--agg mean|median]
       python scripts/nhabe_ablation/eval_recipe.py --name unet_qm --members unet --calib
Members are tags in results/imp/<tag> or model names in results/cmp/<name>. env SUBSET=k scores every k-th test case.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import argparse, os, json, time, numpy as np, pandas as pd, torch
from raincatcher.nhabe import build_index, split_starts, load_year, make_mask, gauge_matrix, dbz_to_rate, canon, consecutive_runs, GAUGE_PIXELS, TEST_YEAR, VAL_YEAR
from raincatcher.unet import norm, denorm, UNet
from raincatcher.backbones import build
from raincatcher.contingency import Accumulator
from raincatcher.utils import inputs_for, load_member, fit_qm, apply_qm, N_IN_REF

ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--members", required=True)
ap.add_argument("--agg", default="mean"); ap.add_argument("--calib", action="store_true"); ap.add_argument("--weights", default=None)
A = ap.parse_args(); N_OUT = 12; dev = "cuda"; SUB = int(os.environ.get("SUBSET", 1))
OUT = pathlib.Path("results/imp" + (f"_sub{SUB}" if SUB > 1 else "")); OUT.mkdir(parents=True, exist_ok=True); (OUT / A.name).mkdir(exist_ok=True)
t0 = time.time(); idx = build_index(); mask_np = make_mask(); mask = torch.from_numpy(mask_np).to(dev)[None, None].float()

members = []
for tag in A.members.split(","):
    mname, n_in, ckpt, meta = load_member(tag)
    ch = (meta.get("args") or {}).get("ch")
    m = UNet(n_in, N_OUT, ch=tuple(int(c) for c in ch.split(","))) if (mname == "unet" and ch) else build(mname, n_in, N_OUT)
    m.load_state_dict(torch.load(ckpt, map_location=dev)); m.to(dev).eval(); members.append((tag, n_in, m))
    print(f"loaded {tag}: {mname} n_in={n_in} from {ckpt}", flush=True)
W = np.array([float(w) for w in A.weights.split(",")]) if A.weights else np.ones(len(members)); W = W / W.sum()
n_par = sum(sum(p.numel() for p in m.parameters()) for _, _, m in members) / 1e6

def predict(frames, run, starts):
    """-> (B, 12, H, W) dBZ ensemble forecast."""
    outs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for (tag, n_in, m), w in zip(members, W):
            x = torch.from_numpy(inputs_for(frames, run, starts, n_in)).to(dev)
            outs.append(denorm(m(norm(x), mask).float()))
    P = torch.stack(outs)
    if A.agg == "median": P = P.median(0).values
    else: P = (P * torch.from_numpy(W).to(dev).float()[:, None, None, None, None]).sum(0)
    return P.cpu().numpy()

qm = None
if A.calib:
    vsub, vframes = load_year(VAL_YEAR, idx); vrun = consecutive_runs(vsub); va = split_starts(vsub)["val"]
    sl = (slice(None), slice(None, None, 5), slice(None, None, 5)); msub = mask_np[sl[1:]]
    pv, ov = [[] for _ in range(N_OUT)], [[] for _ in range(N_OUT)]
    for b0 in range(0, len(va), 16):
        s = va[b0:b0 + 16]; p = predict(vframes, vrun, s)
        for i, s0 in enumerate(s):
            pc = canon(p[i])[sl]; oc = canon(vframes[s0 + N_IN_REF: s0 + N_IN_REF + N_OUT])[sl]
            for k in range(N_OUT): pv[k].append(pc[k][msub]); ov[k].append(oc[k][msub])
    qm = [fit_qm(np.concatenate(pv[k]), np.concatenate(ov[k])) for k in range(N_OUT)]
    np.savez(OUT / A.name / "calib.npz", pq=np.stack([q[0] for q in qm]), oq=np.stack([q[1] for q in qm]))
    del vframes; print(f"calibration fitted on {len(va)} val cases ({time.time()-t0:.0f}s)", flush=True)

sub, frames = load_year(TEST_YEAR, idx); run = consecutive_runs(sub); test = split_starts(sub)["test"][::SUB]
gm = gauge_matrix(sub); st = [s for s, (r, c) in GAUGE_PIXELS.items() if mask_np[r, c]]; gobs = gm[st].to_numpy(); px = np.array([GAUGE_PIXELS[s] for s in st])
acc = Accumulator(N_OUT, [20, 30, 40]); rows = []; B = 8
for b0 in range(0, len(test), B):
    s = test[b0:b0 + B]; p = predict(frames, run, s)
    for i, s0 in enumerate(s):
        pi = canon(p[i])
        if qm is not None: pi = canon(np.stack([apply_qm(pi[k], *qm[k]) for k in range(N_OUT)]))
        acc.update(pi, canon(frames[s0 + N_IN_REF:s0 + N_IN_REF + N_OUT]), mask_np); rate = dbz_to_rate(pi)
        for k in range(N_OUT):
            obs = gobs[s0 + N_IN_REF + k]
            for j, (r, c) in enumerate(px):
                if np.isfinite(obs[j]): rows.append((k + 1, st[j], float(rate[k, r-1:r+2, c-1:c+2].mean() / 6.0), float(obs[j])))
df, mae = acc.table(); df.to_csv(OUT / f"{A.name}_grid.csv", index=False); mae.to_csv(OUT / f"{A.name}_mae.csv", index=False)
pd.DataFrame(rows, columns=["lead", "station", "pred", "obs"]).to_parquet(OUT / f"{A.name}_gauge_pairs.parquet")
json.dump(dict(name=A.name, members=A.members, agg=A.agg, calib=A.calib, params_M=n_par, n_test=int(len(test)), minutes=(time.time()-t0)/60), open(OUT / A.name / "eval_meta.json", "w"))
c20 = df[df.thr == 20].set_index("lead").csi; c30 = df[df.thr == 30].set_index("lead").csi; c40 = df[df.thr == 40].set_index("lead").csi
print(f"== {A.name}: CSI20 @30/60/120 = {c20[3]:.3f}/{c20[6]:.3f}/{c20[12]:.3f}  CSI30 {c30[3]:.3f}/{c30[6]:.3f}/{c30[12]:.3f}  CSI40 @30/60 {c40[3]:.3f}/{c40[6]:.3f}  MAE@60 {mae.mae[5]:.2f}  ({(time.time()-t0)/60:.1f} min)", flush=True)
