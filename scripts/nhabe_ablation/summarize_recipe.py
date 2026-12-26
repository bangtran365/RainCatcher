"""Nha Be, recipe ablation: summary of the runs of train_recipe.py,
results/imp/*_grid.csv (+ reference rows from results/cmp) -> results/imp/summary.md"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import json, os, numpy as np, pandas as pd
R = pathlib.Path(os.environ.get("IMP_DIR", "results/imp")); C = pathlib.Path("results/cmp")
rows = []
def row(name, g, mae, pr, meta, src):
    gc = pr.groupby("lead").apply(lambda d: d.pred.corr(d.obs), include_groups=False) if len(pr) else pd.Series(dtype=float)
    c20 = g[g.thr == 20].set_index("lead").csi; c30 = g[g.thr == 30].set_index("lead").csi; c40 = g[g.thr == 40].set_index("lead").csi
    f20 = g[g.thr == 20].set_index("lead").far
    return dict(name=name, src=src, val_csi20=meta.get("best_val_csi20", np.nan), train_min=meta.get("minutes", np.nan),
                csi20_30=c20[3], csi20_60=c20[6], csi20_120=c20[12], csi20_mean=c20.mean(), csi30_30=c30[3], csi30_60=c30[6], csi30_120=c30[12],
                csi40_30=c40[3], csi40_60=c40[6], far20_60=f20[6], mae_60=mae.mae[5], gcorr_60=gc.get(6, np.nan))
for name in ["sprog", "unet", "simvp"]:
    if not (C / f"{name}_grid.csv").exists(): print(f"reference row {name}: {C / name}_grid.csv not found, skipped"); continue
    meta = json.load(open(C / name / "meta.json")) if (C / name / "meta.json").exists() else {}
    rows.append(row(f"ref:{name}", pd.read_csv(C / f"{name}_grid.csv"), pd.read_csv(C / f"{name}_mae.csv"), pd.read_parquet(C / f"{name}_gauge_pairs.parquet"), meta, "cmp"))
for g in sorted(R.glob("*_grid.csv")):
    name = g.name[:-9]; base = name[:-3] if name.endswith("_qm") else name
    mp = R / base / "meta.json"; mp = mp if mp.exists() else R / base / "eval_meta.json"
    meta = json.load(open(mp)) if mp.exists() else {}
    rows.append(row(name, pd.read_csv(g), pd.read_csv(R / f"{name}_mae.csv"), pd.read_parquet(R / f"{name}_gauge_pairs.parquet"), meta, "imp"))
df = pd.DataFrame(rows); df.to_csv(R / "summary.csv", index=False)
md = "# Improvement experiments, 2023 test set (2,320 sequences)\n\n" + df.drop(columns="src").round(3).to_markdown(index=False)
(R / "summary.md").write_text(md); print(md)
