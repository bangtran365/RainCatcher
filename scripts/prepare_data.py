"""Build the 10-min uint8 frame caches + index for the external datasets (see raincatcher/datasets.py).
  python scripts/prepare_data.py sevir           RainCatcher_data/sevir/raw/*.h5 (VIL, 49 frames @5 min) -> RainCatcher_data/sevir/sevir_vil10.npy (N_ev*25,384,384), sevir_index.parquet, sevir/sevir_missing255.npz
  python scripts/prepare_data.py sevir_missing   only the missing-data map sevir/sevir_missing255.npz (from the raw files, about 10 min with 6 processes)
  python scripts/prepare_data.py taasrad   RainCatcher_data/taasrad19/raw/hdf_archives_raw/hdf_archives/*.hdf5 -> RainCatcher_data/taasrad19/taasrad_dbz10.npy (N,240,240), taasrad_index.parquet, taasrad_mask.npy
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import time, numpy as np, pandas as pd, h5py
from raincatcher.datasets import DIR, RAW

which = sys.argv[1]; t0 = time.time()


def sevir_missing():
    """SEVIR marks pixels without data with 255; the frame array stores them as 0. Their positions are kept in
    sevir_missing255.npz: rows = rows of sevir_vil10.npy with at least one such pixel (sorted), bits = packed boolean images
    (n, 384*384/8, row-major), n255 = their number per row. raincatcher.datasets leaves these pixels out of every score."""
    import multiprocessing as mp
    files = sorted((RAW["sevir"]).glob("SEVIR_VIL_*.h5")); n_ev = [h5py.File(f, "r")["id"].shape[0] for f in files]
    first = np.concatenate([[0], np.cumsum(n_ev)[:-1]])            # first event of each file (same order as the frame array)
    R, B, N = [], [], []
    with mp.get_context("fork").Pool(6) as pool:                   # fork: the module has no __main__ guard
        for rows, bits, n in pool.starmap(_scan_missing, [(str(f), int(e0), int(k)) for f, e0, k in zip(files, first, n_ev)]):
            R += rows; B += bits; N += n
    o = np.argsort(R); R = np.array(R, np.int64)[o]; B = np.stack(B)[o] if B else np.zeros((0, 384 * 384 // 8), np.uint8); N = np.array(N, np.int64)[o]
    np.savez(DIR["sevir"] / "sevir_missing255.npz", rows=R, bits=B, n255=N, n_rows_total=int(sum(n_ev) * 25), files=np.array([f.name for f in files]))
    print(f"missing-data map: {len(R)} of {sum(n_ev) * 25} frames contain code 255, {N.sum()} pixels ({time.time()-t0:.0f}s)", flush=True)


def _scan_missing(f, e0, n):
    rows, bits, cnt = [], [], []
    with h5py.File(f, "r") as h:
        for a in range(0, n, 48):
            v = h["vil"][a:a + 48][..., ::2] == 255                    # (b,384,384,25): the frames kept in the frame array
            for b in np.flatnonzero(v.any((1, 2, 3))):
                for j in np.flatnonzero(v[b].any((0, 1))):
                    img = v[b][..., j]; rows.append((e0 + a + b) * 25 + j); bits.append(np.packbits(img.ravel())); cnt.append(int(img.sum()))
    return rows, bits, cnt

CACHE = DIR[which.split("_")[0]]; CACHE.mkdir(parents=True, exist_ok=True)   # output folder of the dataset (sevir_missing: sevir)

if which == "sevir":
    cat = pd.read_csv(RAW["sevir"] / "CATALOG.csv", low_memory=False); cat = cat[cat.img_type == "vil"].drop_duplicates("id").set_index("id")  # a few events are listed twice (same file/index/time)
    files = sorted(RAW["sevir"].glob("SEVIR_VIL_*.h5")); n_ev = sum(h5py.File(f, "r")["id"].shape[0] for f in files)
    print(f"{len(files)} files, {n_ev} events -> {n_ev * 25} frames", flush=True)
    mm = np.lib.format.open_memmap(CACHE / "sevir_vil10.npy", mode="w+", dtype=np.uint8, shape=(n_ev * 25, 384, 384))
    rows = []; e = 0
    for f in files:
        with h5py.File(f, "r") as h:
            ids = [i.decode() for i in h["id"][:]]; n = len(ids)
            for a in range(0, n, 48):
                v = h["vil"][a:a + 48]                                  # (b,384,384,49) uint8
                v = np.ascontiguousarray(v[..., ::2].transpose(0, 3, 1, 2))  # (b,25,384,384): every 2nd frame = 10 min
                v[v == 255] = 0                                         # missing data; positions kept by sevir_missing()
                mm[(e + a) * 25:(e + a) * 25 + v.shape[0] * 25] = v.reshape(-1, 384, 384)
            for k, i in enumerate(ids):
                r = cat.loc[i]; t = pd.Timestamp(r.time_utc); offs = [int(o) for o in str(r.minute_offsets).split(":")][::2]
                assert len(offs) == 25, (i, len(offs))
                for j, o in enumerate(offs): rows.append((t + pd.Timedelta(minutes=o), e + k, e + k, i, str(r.event_type)))
            e += n; print(f"  {f.name}: {n} events ({time.time()-t0:.0f}s)", flush=True)
    mm.flush(); idx = pd.DataFrame(rows, columns=["t", "run", "event", "id", "event_type"]); idx.to_parquet(CACHE / "sevir_index.parquet")
    print(f"done: {len(idx)} frames, {idx.t.min()} .. {idx.t.max()} ({time.time()-t0:.0f}s)")
    sevir_missing()

elif which == "sevir_missing":
    sevir_missing()

elif which == "taasrad":
    from PIL import Image
    from multiprocessing import Pool
    meta = pd.read_csv(RAW["taasrad"] / "hdf_metadata.csv").set_index("id")
    src = sorted(f for f in (RAW["taasrad"] / "hdf_archives_raw/hdf_archives").glob("*.hdf5") if f.name[:4].isdigit())
    print(f"{len(src)} daily archives, {len(meta)} sequences, {meta.run_length.sum()} frames @5 min", flush=True)
    m = np.array(Image.open(RAW["taasrad"] / "mask.png")); m = m if m.ndim == 2 else m[..., 0]; m = m > 0
    mask = m.reshape(240, 2, 240, 2).all((1, 3)); np.save(CACHE / "taasrad_mask.npy", mask)

    def one(f):
        """-> list of (seq id, uint8 frames (T/2,240,240), start time). Values are dBZ float16 (0 or 10..52.5):
        2x2 block mean in linear Z, every 2nd frame (10 min), stored as round(dBZ * 255 / 65)."""
        out = []; md = meta[meta.start_datetime.str.startswith(f"{f.name[:4]}-{f.name[4:6]}-{f.name[6:8]}")].sort_values("start_datetime")
        with h5py.File(f, "r") as h:
            keys = sorted(h.keys(), key=int); assert len(keys) == len(md), (f.name, len(keys), len(md))
            for k in keys:
                a = h[k][::2].astype(np.float32); T = len(a); assert len(h[k]) == md.iloc[int(k)].run_length, (f.name, k)
                z = (10.0 ** (a / 10.0)) * (a > 0); z = z.reshape(T, 240, 2, 240, 2).mean((2, 4))
                d = np.where(z > 0, 10.0 * np.log10(np.maximum(z, 1e-6)), 0.0)
                out.append((int(md.index[int(k)]), np.clip(np.round(np.clip(d, 0, 65) * (255.0 / 65.0)), 0, 255).astype(np.uint8), pd.Timestamp(md.iloc[int(k)].start_datetime)))
        return out
    arrs, rows, run = [], [], 0
    with Pool(8) as pool:
        for i, res in enumerate(pool.imap(one, src)):
            for k, a, t0s in res:
                arrs.append(a); rows.extend((t0s + pd.Timedelta(minutes=10 * j), run, k) for j in range(len(a))); run += 1
            if i % 100 == 0: print(f"  {i}/{len(src)} files, {run} sequences ({time.time()-t0:.0f}s)", flush=True)
    arr = np.concatenate(arrs); np.save(CACHE / "taasrad_dbz10.npy", arr)
    idx = pd.DataFrame(rows, columns=["t", "run", "seq"]); idx.to_parquet(CACHE / "taasrad_index.parquet")
    print(f"done: {arr.shape} frames, {idx.t.min()} .. {idx.t.max()}, mask valid {mask.mean():.3f} ({time.time()-t0:.0f}s)")
