#!/usr/bin/env python
"""Exact probabilistic verification of the 20-member STEPS ensemble.

The project scorer (scripts/score_pysteps.py) hands the member fraction to the verifier in half precision. Nine of its twenty
levels (1, 2, 4, 8, 9, 11, 13, 16 and 18 of 20 members) then fall just below the grid value they should reach, so that the
decisions "at least k members" were evaluated for k = 2, 3, 5, 6, 7, 9, 10, 12, 14, 15, 17 and 19 only. The Brier score is
not affected, but the ROC area and the best CSI over thresholds are (the decision "at least one member" is missing).

This script reruns the ensemble with the same configuration and the same per-window seed and stores, for every test window,
the histogram of the member COUNT by observed outcome, from which every probabilistic score follows exactly:
    analysis/out/<ds>__steps_prob.npz    h[N, K, L, 21, 2]      member count x [no event, event], usable pixels
                                         mean_counts[N, L, T, 3] hits, misses, false alarms of the ensemble mean
                                         start, day, thr, thr_score
The ensemble-mean counts must reproduce results/<ds>/score/steps.npz (same members), and the Brier sums must agree with it
up to the half-precision rounding. Nothing under results/ is written. The run is resumable (<ds>__steps_prob.part.npz).

usage (from anywhere):  NPROC=48 nice -n 10 python analysis/steps_prob.py --ds taasrad [--limit 96]
"""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import os; os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
from multiprocessing import Pool
os.chdir(ROOT)
from raincatcher.datasets import Dataset, N_IN, N_OUT

ap = argparse.ArgumentParser(); ap.add_argument("--ds", default="nhabe"); ap.add_argument("--limit", type=int, default=0, help="only this many windows (smoke test)")
A = ap.parse_args(); NPROC = int(os.environ.get("NPROC", 48)); NM = 20
OUT = pathlib.Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
ds = Dataset(A.ds); S = ds.spec
index = ds.index(); sub, frames = ds.frames((S.test_year,), index); test = ds.test_split(sub, confirm=False, subset=1)
mask_np = np.asarray(ds.mask(), bool); day = sub["day"].to_numpy(); K = len(S.thr); T = len(S.thr_score)
print(f"{A.ds}: test set {len(test)} windows; {NPROC} workers; thresholds {tuple(S.thr)}", flush=True)


def _init():
    global _lk, _nc, _tr
    from pysteps import motion, nowcasts
    from pysteps.utils import transformation
    _lk = motion.get_method("LK"); _nc = nowcasts; _tr = transformation


def run(i):
    """One test window: the STEPS call of scripts/score_pysteps.py, then counts instead of fields."""
    import io, contextlib
    start = int(test[i]); x = ds.decode(frames[start: start + N_IN + N_OUT]); xin, y = x[:N_IN], x[N_IN:]
    R = ds.to_rate(xin); ok = True
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            dBR, _ = _tr.dB_transform(R, threshold=0.1, zerovalue=-15.0)
            v = _lk(dBR, verbose=False)
            e = _nc.get_method("steps")(dBR, v, N_OUT, n_ens_members=NM, n_cascade_levels=6, precip_thr=-10.0, kmperpixel=S.km_per_px, timestep=10,
                                        noise_method="nonparametric", vel_pert_method="bps", mask_method="incremental", seed=start, num_workers=1)
            e = np.nan_to_num(_tr.dB_transform(e, threshold=-10.0, inverse=True)[0])  # (20, 12, H, W) rate
            members = np.stack([ds.from_rate(m) for m in e]); p = ds.from_rate(e.mean(0))
        except Exception as ex:      # the project scorer falls back to persistence; no such case occurred in its runs
            print(f"steps failed at {start}: {ex!r}", file=sys.stderr); ok = False; p = np.repeat(xin[-1:], N_OUT, 0); members = np.repeat(p[None], NM, 0)
    # the ensemble mean as the project scorer saw it: canonical floor, half-precision transfer, floor again
    p = np.nan_to_num(p).astype(np.float32); p = np.where(p < S.floor, 0.0, p).astype(np.float32).astype(np.float16).astype(np.float32)
    yf = y
    if S.floor > 0: p = np.where(p < S.floor, 0.0, p).astype(np.float32); yf = np.where(y < S.floor, 0.0, y).astype(np.float32)
    vt = ds.target_valid(sub, start); ml = mask_np[None] if vt is None else mask_np[None] & vt     # (1|12, H, W) scored pixels per lead
    mc = np.zeros((N_OUT, T, 3), np.int64)
    for j, t in enumerate(S.thr_score):
        pb = (p >= np.float32(t)) & ml; ob = (yf >= np.float32(t)) & ml
        mc[:, j, 0] = (pb & ob).sum((1, 2)); mc[:, j, 1] = (~pb & ob).sum((1, 2)); mc[:, j, 2] = (pb & ~ob).sum((1, 2))
    h = np.zeros((K, N_OUT, NM + 1, 2), np.int64)
    for k, t in enumerate(S.thr):
        cnt = (members >= t).sum(0).astype(np.int64); ob = (yf >= np.float32(t)).astype(np.int64)
        for l in range(N_OUT):
            mm = ml[l] if len(ml) > 1 else ml[0]; h[k, l] = np.bincount(cnt[l][mm] * 2 + ob[l][mm], minlength=2 * (NM + 1)).reshape(NM + 1, 2)
    return i, h.astype(np.uint32), mc.astype(np.uint32), ok


def main():
    N = len(test); part = OUT / f"{A.ds}__steps_prob.part.npz"; final = OUT / f"{A.ds}__steps_prob.npz"; tmp = OUT / f"{A.ds}__steps_prob.tmp.npz"
    H = np.zeros((N, K, N_OUT, NM + 1, 2), np.uint32); M = np.zeros((N, N_OUT, T, 3), np.uint32); done = np.zeros(N, bool); okf = np.ones(N, bool)
    if part.exists():
        z = np.load(part)
        if np.array_equal(z["start"], test): H, M, done, okf = z["h"], z["mean_counts"], z["done"], z["ok"]; print(f"resuming: {int(done.sum())} of {N} windows done", flush=True)
    todo = np.flatnonzero(~done)
    if A.limit: todo = todo[: A.limit]

    def save():
        np.savez_compressed(tmp, h=H, mean_counts=M, done=done, ok=okf, start=test, day=day[test + N_IN], thr=np.array(S.thr), thr_score=np.array(S.thr_score), n_members=NM); os.replace(tmp, part)

    t0 = time.time(); last = t0
    if len(todo):
        with Pool(NPROC, initializer=_init) as pool:
            for n, (i, h, mc, ok) in enumerate(pool.imap_unordered(run, [int(i) for i in todo], chunksize=1)):
                H[i], M[i], done[i], okf[i] = h, mc, True, ok
                if time.time() - last > 600: save(); last = time.time(); print(f"  {int(done.sum())}/{N} windows ({(time.time()-t0)/60:.0f} min)", flush=True)
    save(); print(f"{A.ds}: {int(done.sum())} of {N} windows done, {int((~okf).sum())} failed ({(time.time()-t0)/60:.1f} min)", flush=True)
    # ----- verification against the stored scores of the same ensemble
    ref = dict(np.load(ROOT / "results" / A.ds / "score" / "steps.npz")); sel = done
    same = bool(np.array_equal(ref["start"], test)); jj = [list(np.round(ref["thr"], 3)).index(round(float(t), 3)) for t in S.thr_score]
    rc = ref["counts"][:, :, jj].astype(np.int64); ident = bool(np.array_equal(rc[sel], M[sel].astype(np.int64))); nd = int((rc[sel] != M[sel].astype(np.int64)).any((1, 2, 3)).sum())
    q = np.arange(NM + 1) / NM; br = (H[..., 0].astype(np.float64) * q ** 2 + H[..., 1].astype(np.float64) * (1 - q) ** 2).sum(-1)      # (N, K, L) Brier sums with exact fractions
    rel = np.abs(br[sel] - ref["brier"][sel]).sum() / max(ref["brier"][sel].sum(), 1e-9)
    npx = H[sel].sum((-1, -2)); print(f"  same windows as the stored score: {same}; ensemble-mean counts identical: {ident} (windows that differ: {nd} of {int(sel.sum())}); "
                                      f"Brier sums: relative L1 difference {rel:.2e}; pixels per field constant: {bool((npx == npx.flat[0]).all())} ({int(npx.flat[0])})", flush=True)
    if done.all(): os.replace(part, final); print(f"saved {final}", flush=True)


if __name__ == "__main__":
    main()
