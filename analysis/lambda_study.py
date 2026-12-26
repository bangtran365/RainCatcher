#!/usr/bin/env python
"""Sensitivity of RainCatcher to the weight of the classification loss (lambda in Section IV-C).

Runs the UNCHANGED project scripts (scripts/train.py, scripts/score.py) with one argument changed (--lam_cls; the
manuscript's lambda is proportional to it, and 1000 is the value of every reported model), and with the results directory
redirected to analysis/out/lam/results/<ds>/, so that nothing under results/ is written:
    out/lam/results/<ds>/lam<value>/                     checkpoint, history, meta (as scripts/train.py writes them)
    out/lam/results/<ds>/score/lam<value>__cls_qm_tta.*  composite, CSI-optimal thresholds, quantile mapping, 8-pass TTA
    out/lam/results/<ds>/score/lam<value>__qm_tta.*      regression head, quantile mapping, 8-pass TTA
The reference (lambda x 1) is the reported model itself (results/<ds>/score/<ours>__cls_qm_tta.npz and its two further seeds).

usage (from anywhere):  python analysis/lambda_study.py train --ds taasrad --lam 250
                        python analysis/lambda_study.py score --ds taasrad --lam 250 --what cls
                        python analysis/lambda_study.py score --ds taasrad --lam 250 --what reg
"""
import sys, pathlib, os, runpy, argparse
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
BASE = pathlib.Path(__file__).resolve().parent / "out" / "lam"

ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=("train", "score")); ap.add_argument("--ds", default="taasrad"); ap.add_argument("--lam", type=float, required=True)
ap.add_argument("--what", default="cls", choices=("cls", "reg")); ap.add_argument("--max_steps", type=int, default=0); ap.add_argument("--epochs", type=int, default=32); ap.add_argument("--tag", default=None)
A = ap.parse_args(); tag = A.tag or f"lam{A.lam:g}"

import raincatcher.datasets as D


def _results_dir(self):
    d = BASE / "results" / self.name; d.mkdir(parents=True, exist_ok=True); return d


D.Dataset.results_dir = _results_dir                       # every output of the two scripts goes below out/lam/
BASE.mkdir(parents=True, exist_ok=True); os.chdir(BASE)     # scripts/score.py looks for results/<ds>/<tag> relative to the working directory
if A.mode == "train":
    sys.argv = ["train.py", "--ds", A.ds, "--arch", "unet", "--tag", tag, "--cls", "--epochs", str(A.epochs), "--compile", "--lam_cls", str(A.lam), "--workers", "10"] + (["--max_steps", str(A.max_steps)] if A.max_steps else [])
    runpy.run_path(str(ROOT / "scripts" / "train.py"), run_name="__main__")
else:
    name, flags = (f"{tag}__cls_qm_tta", ["--tta", "--calib", "--cls"]) if A.what == "cls" else (f"{tag}__qm_tta", ["--tta", "--calib"])
    sys.argv = ["score.py", "--ds", A.ds, "--name", name, "--members", tag] + flags
    runpy.run_path(str(ROOT / "scripts" / "score.py"), run_name="__main__")
