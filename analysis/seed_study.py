#!/usr/bin/env python
"""Training-seed spread of the plain-recipe U-Net baseline (Table S4 of the supplement).

Runs the UNCHANGED project script scripts/train.py with the arguments of the baseline U-Net of the manuscript, read from
results/<ds>/unet/meta.json (--arch unet --plain --compile and the batch size of the dataset), and another --seed. The results
directory is redirected to analysis/out/seeds/results/<ds>/unet_s<seed>/, so that nothing under results/ is
written. The runs are scored, raw and after quantile mapping on the validation set, by analysis/baseline_qm.py:

    python analysis/baseline_qm.py --ds taasrad --tags unet,unet_s1,unet_s2 --no_level \
        --extra_root <abs path>/analysis/out/seeds/results/taasrad --out <abs path>/analysis/out/seeds

The tag unet is the baseline itself (seed 0); in this call it must reproduce its stored raw score and the quantile-mapped
score of the tables (analysis/make_stats.py checks the latter).

usage (from anywhere):  python analysis/seed_study.py --ds taasrad --seed 1
"""
import sys, pathlib, os, json, runpy, argparse
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
BASE = pathlib.Path(__file__).resolve().parent / "out" / "seeds"

ap = argparse.ArgumentParser(); ap.add_argument("--ds", default="taasrad"); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--max_steps", type=int, default=0)
A = ap.parse_args(); tag = f"unet_s{A.seed}"

base = json.load(open(ROOT / "results" / A.ds / "unet" / "meta.json"))["args"]                 # the arguments of the baseline run
assert base["arch"] == "unet" and base["r1"] and base["seed"] == 0 and base["tag"] == "unet" and A.seed != 0, base
FIXED = dict(adv=False, tod=False, cls=False, no_aug=True, compile=True, ch="64,128,256,512,512", loss="base", ema=0.0, lr=2e-4, init=None, pct_start=0.05, max_steps=0,
             train_years=None, hold_year=None, test_year=None, epochs=8)                       # what --plain --compile and the defaults give
assert all(base[k] == v for k, v in FIXED.items()), {k: base[k] for k, v in FIXED.items() if base[k] != v}

import raincatcher.datasets as D


def _results_dir(self):
    d = BASE / "results" / self.name; d.mkdir(parents=True, exist_ok=True); return d


D.Dataset.results_dir = _results_dir                       # every output of the training script goes below out/seeds/
BASE.mkdir(parents=True, exist_ok=True); os.chdir(BASE)
sys.argv = ["train.py", "--ds", A.ds, "--arch", "unet", "--tag", tag, "--plain", "--compile", "--mb", str(base["mb"]), "--workers", str(base["workers"]), "--seed", str(A.seed)] \
    + (["--max_steps", str(A.max_steps)] if A.max_steps else [])
try:
    runpy.run_path(str(ROOT / "scripts" / "train.py"), run_name="__main__")
finally:
    f = BASE / "results" / A.ds / tag / "meta.json"
    if f.exists():                                         # the new run differs from the baseline in the seed and the tag only
        new = json.load(open(f))["args"]; diff = {k: (base.get(k), new.get(k)) for k in set(base) | set(new) if base.get(k) != new.get(k)}
        extra = {k: v for k, v in diff.items() if k not in ("seed", "tag", "max_steps") and not (k not in base and not new[k])}
        print(f"arguments that differ from results/{A.ds}/unet: {diff}" + ("" if not extra else f"   UNEXPECTED: {extra}"), flush=True)
