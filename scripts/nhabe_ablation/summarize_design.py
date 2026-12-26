"""Nha Be, design ablation: summary of the runs of train_design.py, results/v3/*_grid.csv + reference rows
(best pysteps method, plain U-Net, best run of the recipe ablation) -> results/v3/summary.md"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import json, numpy as np, pandas as pd
R = pathlib.Path("results/v3"); REFS = [("results/cmp", "sprog"), ("results/cmp", "unet"), ("results/imp", "unet_2022_aug16_ft_csi"), ("results/imp", "unet_2022_aug16_ft_csi_qm"), ("results/imp", "ens_2022_qm")]
def row(name, d, meta):
    g = pd.read_csv(d / f"{name}_grid.csv"); mae = pd.read_csv(d / f"{name}_mae.csv"); pr = pd.read_parquet(d / f"{name}_gauge_pairs.parquet")
    gc = pr.groupby("lead").apply(lambda x: x.pred.corr(x.obs), include_groups=False) if len(pr) else pd.Series(dtype=float)
    c = {t: g[g.thr == t].set_index("lead").csi for t in (20, 30, 40)}
    return dict(name=name, val_csi20=meta.get("best_val_csi20", np.nan), train_min=meta.get("minutes", np.nan), csi20_30=c[20][3], csi20_60=c[20][6], csi20_120=c[20][12],
                csi20_mean=c[20].mean(), csi30_30=c[30][3], csi30_60=c[30][6], csi30_120=c[30][12], csi30_mean=c[30].mean(), csi40_30=c[40][3], csi40_60=c[40][6], csi40_mean=c[40].mean(),
                mae_60=mae.mae[5], mae_mean=mae.mae.mean(), gcorr_60=gc.get(6, np.nan))
rows = []
for d, name in REFS:
    if not (pathlib.Path(d) / f"{name}_grid.csv").exists(): print(f"reference row {name}: {d}/{name}_grid.csv not found, skipped"); continue
    base = name[:-3] if name.endswith("_qm") else name; mp = pathlib.Path(d) / base / "meta.json"
    rows.append(row(name, pathlib.Path(d), json.load(open(mp)) if mp.exists() else {})); rows[-1]["name"] = f"ref:{name}"
for g in sorted(R.glob("*_grid.csv")):
    name = g.name[:-9]; base = name.split("__")[0]; mp = R / base / "meta.json"
    if name.startswith("chk_"): continue
    rows.append(row(name, R, json.load(open(mp)) if mp.exists() else {}))
df = pd.DataFrame(rows); df.to_csv(R / "summary.csv", index=False)
md = "# Design ablation, 2023 test set (2,320 sequences)\n\n" + df.round(3).to_markdown(index=False); (R / "summary.md").write_text(md); print(md)
