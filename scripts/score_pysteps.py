"""Run and score the non-learned methods (pySTEPS) with per-sequence statistics, any dataset.
persistence | lk (Lucas-Kanade extrapolation) | sprog | anvil | steps (20-member ensemble: mean field scored as 'steps',
exceedance probabilities = member fractions scored as probabilistic forecast) | linda (slow, use SUBSET).
Outputs results/<ds>/score/<method>.npz (+ .json; nhabe: _gauge_pairs.parquet).  env: NPROC (default 48), SUBSET, CONFIRM.
usage: python scripts/score_pysteps.py --ds nhabe --methods persistence,lk,sprog,anvil,steps
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import os; os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse, time, json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from raincatcher.datasets import Dataset, N_IN, N_OUT
from raincatcher.verification import SeqAcc

ap = argparse.ArgumentParser(); ap.add_argument("--ds", default="nhabe"); ap.add_argument("--methods", default="persistence,lk,sprog,anvil,steps")
ap.add_argument("--train_years", default=None); ap.add_argument("--hold_year", type=int, default=None); ap.add_argument("--test_year", type=int, default=None); ap.add_argument("--suffix", default="")
A = ap.parse_args()
SUB = int(os.environ.get("SUBSET", 1)); CONFIRM = bool(os.environ.get("CONFIRM")); NPROC = int(os.environ.get("NPROC", 48))
ds = Dataset(A.ds, [int(y) for y in A.train_years.split(",")] if A.train_years else None, A.hold_year, A.test_year); S = ds.spec; OUT = ds.results_dir() / ("score_confirm" if CONFIRM else "score"); OUT.mkdir(exist_ok=True)
index = ds.index(); sub, frames = ds.frames((S.test_year,), index); test = ds.test_split(sub, confirm=CONFIRM, subset=SUB)
if os.environ.get("ONLY"): test = test[np.isin(test, np.load(os.environ["ONLY"]))]   # positions of the windows to run (a part of the test set)
OLDRULE = bool(os.environ.get("OLDRULE"))      # also score with the static mask only (missing SEVIR pixels as zeros, the rule before 2026-12-20) -> <method><suffix>__oldrule.npz
mask_np = ds.mask(); day = sub["day"].to_numpy(); tsec = (sub["t"] - pd.Timestamp("2000-01-01")).dt.total_seconds().to_numpy()
gauge = A.ds == "nhabe"
if gauge:
    from raincatcher.nhabe import gauge_matrix, dbz_to_rate, GAUGE_PIXELS
    gm = gauge_matrix(sub); st = [s for s, (r, c) in GAUGE_PIXELS.items() if mask_np[r, c]]; gobs = gm[st].to_numpy(); px = np.array([GAUGE_PIXELS[s] for s in st])
print(f"{A.ds}: test set {len(test)} sequences (subset {SUB}, confirm {CONFIRM}); {NPROC} workers", flush=True)


def _init():
    global _lk, _nc, _tr, _extrap
    from pysteps import motion, nowcasts, extrapolation
    from pysteps.utils import transformation
    _lk = motion.get_method("LK"); _nc = nowcasts; _tr = transformation; _extrap = extrapolation.get_method("semilagrangian")


def run(args):
    start, method = args
    import io, contextlib
    x = ds.decode(frames[start: start + N_IN + N_OUT]); xin, y = x[:N_IN], x[N_IN:]
    R = ds.to_rate(xin); prob = None
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            if method == "persistence":
                p = np.repeat(xin[-1:], N_OUT, 0)
            else:
                dBR, _ = _tr.dB_transform(R, threshold=0.1, zerovalue=-15.0)
                v = _lk(dBR, verbose=False)
                if method == "lk":
                    p = _extrap(xin[-1], v, N_OUT, outval=0.0)
                elif method == "sprog":
                    p = _nc.get_method("sprog")(dBR, v, N_OUT, n_cascade_levels=6, precip_thr=-10.0)
                    p = ds.from_rate(_tr.dB_transform(p, threshold=-10.0, inverse=True)[0])
                elif method == "anvil":
                    p = ds.from_rate(_nc.get_method("anvil")(R, v, N_OUT, n_cascade_levels=6, ar_order=2, ar_window_radius=25))
                elif method == "steps":
                    e = _nc.get_method("steps")(dBR, v, N_OUT, n_ens_members=20, n_cascade_levels=6, precip_thr=-10.0, kmperpixel=S.km_per_px, timestep=10,
                                                noise_method="nonparametric", vel_pert_method="bps", mask_method="incremental", seed=int(start), num_workers=1)
                    e = np.nan_to_num(_tr.dB_transform(e, threshold=-10.0, inverse=True)[0])  # (20, 12, H, W) rate
                    members = np.stack([ds.from_rate(m) for m in e]); p = ds.from_rate(e.mean(0))
                    prob = np.stack([(members >= t).mean(0) for t in S.thr])[None]  # (1, n_cls, 12, H, W)
                elif method == "linda":
                    p = ds.from_rate(_nc.get_method("linda")(R[1:], v, N_OUT, feature_method="blob", add_perturbations=False, num_workers=1))
        except Exception as ex:
            print(f"{method} failed at {start}: {ex!r}", file=sys.stderr); p = np.repeat(xin[-1:], N_OUT, 0)
    p = np.nan_to_num(p).astype(np.float32); p = np.where(p < S.floor, 0.0, p)
    rows = []
    if gauge:
        rate = dbz_to_rate(p)
        for k in range(N_OUT):
            obs = gobs[start + N_IN + k]
            for j, (r, c) in enumerate(px):
                if np.isfinite(obs[j]): rows.append((k + 1, st[j], float(rate[k, r-1:r+2, c-1:c+2].mean() / 6.0), float(obs[j])))
    return start, p.astype(np.float16), (None if prob is None else prob[0].astype(np.float16)), rows  # fields go back to the parent, which verifies on the GPU


def main():
    t0 = time.time(); import torch; dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda": torch.cuda.set_per_process_memory_fraction(0.1)
    mask_dev = torch.from_numpy(mask_np).to(dev)[None, None]
    with Pool(NPROC, initializer=_init) as pool:
        for method in A.methods.split(","):
            t1 = time.time(); rows, starts = [], []; acc = SeqAcc(N_OUT, S.thr_score, prob_thr=(S.thr if method == "steps" else ()), floor=S.floor, dev=dev)
            acc_old = SeqAcc(N_OUT, S.thr_score, prob_thr=(S.thr if method == "steps" else ()), floor=S.floor, dev=dev) if OLDRULE else None
            for n, (s0, p, prob, rw) in enumerate(pool.imap(run, [(int(s), method) for s in test], chunksize=2)):
                y = torch.from_numpy(ds.decode(frames[s0 + N_IN: s0 + N_IN + N_OUT])).to(dev)[None]
                vt = ds.target_valid(sub, s0); sm = mask_dev if vt is None else mask_dev & torch.from_numpy(vt).to(dev)[None]
                pt = torch.from_numpy(p.astype(np.float32)).to(dev)[None]; pr = None if prob is None else torch.from_numpy(prob.astype(np.float32)).to(dev)[None]
                acc.update(pt, y, sm, prob=pr)
                if acc_old is not None: acc_old.update(pt, y, mask_dev, prob=pr)
                rows.extend(rw); starts.append(s0)
                if n % 500 == 0: print(f"  {method} {n}/{len(test)} {time.time()-t1:.0f}s", flush=True)
            res = acc.result(); starts = np.array(starts); res.update(start=starts, day=day[starts + N_IN], t0=tsec[starts])
            np.savez_compressed(OUT / f"{method}{A.suffix}.npz", **res)
            if acc_old is not None: r0 = acc_old.result(); r0.update(start=starts, day=day[starts + N_IN], t0=tsec[starts]); np.savez_compressed(OUT / f"{method}{A.suffix}__oldrule.npz", **r0)
            if gauge: pd.DataFrame(rows, columns=["lead", "station", "pred", "obs"]).to_parquet(OUT / f"{method}{A.suffix}_gauge_pairs.parquet")
            json.dump(dict(name=method + A.suffix, ds=A.ds, members=method, n_test=int(len(test)), confirm=CONFIRM, subset=SUB, sec_per_seq=(time.time() - t1) * NPROC / len(test), minutes=(time.time() - t1) / 60, **ds.years_dict()), open(OUT / f"{method}{A.suffix}.json", "w"))
            from raincatcher.verification import summarize
            s = summarize(res); j = [list(S.thr_score).index(t) for t in S.thr[:3]]
            print(f"== {method}: CSI{S.thr[0]:g} @30/60/120 = {s['csi'][2, j[0]]:.3f}/{s['csi'][5, j[0]]:.3f}/{s['csi'][11, j[0]]:.3f}  CSI{S.thr[1]:g} {s['csi'][2, j[1]]:.3f}/{s['csi'][5, j[1]]:.3f}/{s['csi'][11, j[1]]:.3f}  "
                  f"CSI{S.thr[2]:g} @30/60 {s['csi'][2, j[2]]:.3f}/{s['csi'][5, j[2]]:.3f}  MAE@60 {s['mae'][5]:.2f}  {'Brier@60 ' + '/'.join(f'{b:.4f}' for b in s['brier'][:, 5]) + '  ' if 'brier' in s else ''}({(time.time()-t1)/60:.1f} min)", flush=True)
    print(f"CLASSICAL DONE {A.ds} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
