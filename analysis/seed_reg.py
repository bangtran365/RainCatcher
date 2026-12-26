#!/usr/bin/env python
"""Regression head of a RainCatcher seed after quantile mapping (8-pass TTA): row (5) of Table VII for the three seeds,
for the seed check of the attribution in Section VI-B.

Runs the UNCHANGED project scorer scripts/score.py (--tta --calib, i.e. the regression head without the exceedance
head; the quantile maps are fitted on the validation set by the scorer) on a copy of the checkpoint of the seed, with the
results directory redirected to analysis/out/seeds/results/<ds>/, so that nothing under results/ is written:
    out/seeds/results/<ds>/<tag>/best.pt, meta.json      copies of the checkpoint and its record
    out/seeds/results/<ds>/score/<tag>__qm_tta.npz       the score file (same format as results/<ds>/score/*.npz)
The composite of the same seeds is the stored score results/<ds>/score/<tag>__cls_qm_tta.npz. analysis/make_stats.py
compares the score of seed 0 with the row "reg_qm_tta" of the decoding study.

usage (from anywhere):  python analysis/seed_reg.py --ds taasrad --tag v4_cls_s1
"""
import sys, pathlib, os, runpy, argparse, shutil
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
BASE = pathlib.Path(__file__).resolve().parent / "out" / "seeds"

ap = argparse.ArgumentParser(); ap.add_argument("--ds", required=True); ap.add_argument("--tag", required=True)
A = ap.parse_args()

import raincatcher.datasets as D


def _results_dir(self):
    d = BASE / "results" / self.name; d.mkdir(parents=True, exist_ok=True); return d


D.Dataset.results_dir = _results_dir                       # every output of the scorer goes below out/seeds/
roots = [ROOT / "results" / A.ds] + ([ROOT / "results" / r for r in ("v3", "imp", "cmp")] if A.ds == "nhabe" else [])     # the search order of the scorer
src = next((r / A.tag for r in roots if (r / A.tag / "best.pt").exists()), None)
assert src is not None, f"no checkpoint for {A.tag}"
dst = BASE / "results" / A.ds / A.tag; dst.mkdir(parents=True, exist_ok=True)
for f in ("best.pt", "meta.json"):
    if not (dst / f).exists(): shutil.copy2(src / f, dst / f)
print("checkpoint", src, "->", dst, flush=True)
os.chdir(BASE)                                             # scripts/score.py looks for results/<ds>/<tag> relative to the working directory
sys.argv = ["score.py", "--ds", A.ds, "--name", f"{A.tag}__qm_tta", "--members", A.tag, "--tta", "--calib"]
runpy.run_path(str(ROOT / "scripts" / "score.py"), run_name="__main__")
