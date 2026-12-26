"""Nha Be radar and rain-gauge loading utilities, and the data paths of the repository.

Facts baked in here (established on the data; see docs/DATA.md):
- Radar HDF5 files: RainCatcher_data/nhabe/radar/radarYYYY/dbz-Tmm-YYYY.hdf5, one dataset per frame,
  key 'YYYYMMDDHHMM' in UTC, 330x330 float32 dBZ, 0 = no echo.
- Frames exist 06:00-15:50 UTC only, at 10-min cadence, May 15 - Dec 15.
- Gauges are local time (UTC+7), 10-min accumulation labelled at interval END.
"""
from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]      # the repository root; results/ are written here
# All data live in a separate folder, RainCatcher_data, next to the code folder, with one subfolder per dataset
# (nhabe, sevir, taasrad19). Set the environment variable RAINCATCHER_DATA if the data folder is somewhere else.
DATA_DIR = Path(os.environ.get("RAINCATCHER_DATA", ROOT.parent / "RainCatcher_data")).resolve()
NHABE_DIR = DATA_DIR / "nhabe"
RADAR_DIR = NHABE_DIR / "radar"
CACHE_DIR = NHABE_DIR          # processed Nha Be files: radar_index.parquet, mask.npy, echo_freq_2023_10.npy
GAUGE_PARQUET = NHABE_DIR / "rain_gauge" / "gauges_all_stations.parquet"   # merged table of the 12 gauges (processed data)

STEP = pd.Timedelta(minutes=10)
LOCAL_OFFSET = pd.Timedelta(hours=7)
GRID = 330
CENTRE = (165, 165)  # row, col of the radar
KM_PER_PIXEL = 0.9

# Gauge pixel (row, col) found by the per-pixel correlation peak of radar rain rate against each gauge (2023). +-2 px.
GAUGE_PIXELS: dict[str, tuple[int, int]] = {
    "Nha-Be": (161, 168),
    "Thu-Duc": (142, 167),
    "Cat-Lai": (151, 169),
    "Di-An-1": (136, 169),
    "Binh-Chanh": (161, 146),
    "Thu-Dau-Mot": (118, 151),
    "Can-Gio": (194, 194),
    "Phuoc-Hoi": (186, 231),
    "Ben-Tre": (215, 121),
    "Ta-Lai": (76, 239),
    "Vinh-Hung": (138, 51),
    "Can-Tho": (245, 51),
}


# --------------------------------------------------------------------------- index
def build_index(force: bool = False) -> pd.DataFrame:
    """Return a DataFrame with one row per radar frame: t (UTC), file, key.

    Cached at RainCatcher_data/nhabe/radar_index.parquet. Its column `file` keeps the form data/radar/radar<year>/<file> of the
    original runs; radar_file() resolves it under RADAR_DIR.
    """
    cache = CACHE_DIR / "radar_index.parquet"
    if cache.exists() and not force:
        return pd.read_parquet(cache)
    rows = []
    for f in sorted(RADAR_DIR.glob("radar*/dbz-T*-*.hdf5")):
        with h5py.File(f, "r") as h:
            for k in h.keys():
                rows.append((pd.Timestamp(k, tz=None) if False else pd.to_datetime(k, format="%Y%m%d%H%M"),
                             f"data/radar/{f.parent.name}/{f.name}", k))
    idx = pd.DataFrame(rows, columns=["t", "file", "key"]).sort_values("t").reset_index(drop=True)
    idx = idx.drop_duplicates("t", keep="first").reset_index(drop=True)
    CACHE_DIR.mkdir(exist_ok=True)
    idx.to_parquet(cache)
    return idx


def radar_file(rel: str) -> Path:
    """Path of a monthly radar file named in the index (data/radar/radar<year>/<file>)."""
    p = Path(rel)
    return RADAR_DIR / p.parent.name / p.name


def consecutive_runs(index: pd.DataFrame) -> np.ndarray:
    """Label each frame with a run id; a new run starts whenever the gap != 10 min.

    Because radar stops at 15:50 UTC and restarts at 06:00 UTC, this automatically
    splits at the daily boundary and at data holes.
    """
    t = index["t"].to_numpy()
    gap = np.diff(t) != np.timedelta64(10, "m")
    return np.concatenate([[0], np.cumsum(gap)])


def sequence_starts(index: pd.DataFrame, n_in: int, n_out: int) -> np.ndarray:
    """Positions i in `index` such that frames i .. i+n_in+n_out-1 are all consecutive."""
    run = consecutive_runs(index)
    L = n_in + n_out
    n = len(index)
    ok = np.zeros(n, dtype=bool)
    if n >= L:
        ok[: n - L + 1] = run[: n - L + 1] == run[L - 1 :]
    return np.flatnonzero(ok)


# --------------------------------------------------------------------------- loading
class RadarReader:
    """Keeps HDF5 handles open and reads frames by index position."""

    def __init__(self, index: pd.DataFrame):
        self.index = index
        self._files: dict[str, h5py.File] = {}

    def _h(self, rel: str) -> h5py.File:
        if rel not in self._files:
            self._files[rel] = h5py.File(radar_file(rel), "r")
        return self._files[rel]

    def frame(self, i: int) -> np.ndarray:
        row = self.index.iloc[i]
        return self._h(row["file"])[row["key"]][...].astype(np.float32)

    def frames(self, positions) -> np.ndarray:
        return np.stack([self.frame(int(i)) for i in positions])

    def sequence(self, start: int, length: int) -> np.ndarray:
        return self.frames(range(start, start + length))

    def close(self):
        for h in self._files.values():
            h.close()
        self._files.clear()


def load_year(year: int, index: pd.DataFrame | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Load every frame of one year into memory (~5.5 GB/year). Returns (sub-index, array)."""
    index = build_index() if index is None else index
    sub = index[index["t"].dt.year == year].reset_index(drop=True)
    out = np.empty((len(sub), GRID, GRID), dtype=np.float32)
    for rel, grp in sub.groupby("file", sort=False):
        with h5py.File(radar_file(rel), "r") as h:
            for i, k in zip(grp.index, grp["key"]):
                out[i] = h[k][...]
    return sub, out


# --------------------------------------------------------------------------- mask
def echo_frequency(year: int = 2023, thresh_dbz: float = 10.0, force: bool = False) -> np.ndarray:
    """Fraction of frames with dBZ > thresh at each pixel (cached)."""
    cache = CACHE_DIR / f"echo_freq_{year}_{thresh_dbz:g}.npy"
    if cache.exists() and not force:
        return np.load(cache)
    sub, arr = load_year(year)
    freq = (arr > thresh_dbz).mean(axis=0).astype(np.float32)
    CACHE_DIR.mkdir(exist_ok=True)
    np.save(cache, freq)
    return freq


def radial_profile(freq: np.ndarray, n_az: int = 360) -> tuple[np.ndarray, np.ndarray]:
    """Mean echo frequency per 1-degree azimuth sector (ignoring range < 10 px), and per range ring."""
    rr, cc = np.indices(freq.shape)
    dy, dx = rr - CENTRE[0], cc - CENTRE[1]
    r = np.hypot(dy, dx)
    az = (np.degrees(np.arctan2(dx, -dy)) + 360) % 360  # 0 = north, clockwise
    az_bin = np.minimum((az / (360 / n_az)).astype(int), n_az - 1)
    sel = (r > 10) & (r < 160)
    az_prof = np.bincount(az_bin[sel], weights=freq[sel], minlength=n_az) / np.maximum(
        np.bincount(az_bin[sel], minlength=n_az), 1)
    r_bin = r.astype(int)
    r_prof = np.bincount(r_bin.ravel(), weights=freq.ravel()) / np.maximum(np.bincount(r_bin.ravel()), 1)
    return az_prof, r_prof


def make_mask(year: int = 2023, force: bool = False, inner_px: int = 12, max_range_px: int = 160,
              lo: float = 0.6, hi: float = 1.6) -> np.ndarray:
    """Boolean mask, True = usable pixel. Cached at RainCatcher_data/nhabe/mask.npy.

    Removes: range > max_range_px; the centre cone (range < inner_px, where the 2023
    echo-frequency field is chaotic); pixels whose echo frequency deviates from a 21x21
    median-filtered neighbourhood by a factor outside [lo, hi] (blocked spokes, clutter);
    and 0.5-degree azimuth sectors whose mean frequency deviates > 20 % from a 30-degree
    rolling median (the bright ray at ~119 deg).
    """
    from scipy.ndimage import median_filter
    cache = CACHE_DIR / "mask.npy"
    if cache.exists() and not force:
        return np.load(cache)
    freq = echo_frequency(year)
    rr, cc = np.indices(freq.shape)
    dy, dx = rr - CENTRE[0], cc - CENTRE[1]
    r = np.hypot(dy, dx)
    az = (np.degrees(np.arctan2(dx, -dy)) + 360) % 360
    local = median_filter(freq, size=21)
    ratio = freq / np.maximum(local, 1e-3)
    b = np.minimum((az * 2).astype(int), 719)
    sel = (r > 10) & (r < max_range_px)
    prof = np.bincount(b[sel], weights=freq[sel], minlength=720) / np.maximum(np.bincount(b[sel], minlength=720), 1)
    roll = median_filter(prof, size=61, mode="wrap")
    bad_az = (prof / np.maximum(roll, 1e-3) < 0.8) | (prof / np.maximum(roll, 1e-3) > 1.25)
    mask = (r <= max_range_px) & (r >= inner_px) & (ratio >= lo) & (ratio <= hi) & ~bad_az[b]
    CACHE_DIR.mkdir(exist_ok=True)
    np.save(cache, mask)
    return mask


# --------------------------------------------------------------------------- Z-R
def dbz_to_rate(dbz: np.ndarray, a: float = 200.0, b: float = 1.6, min_dbz: float = 10.0) -> np.ndarray:
    """Marshall-Palmer Z = a R^b. Returns mm/h; dBZ below min_dbz -> 0."""
    z = 10.0 ** (np.asarray(dbz, dtype=np.float32) / 10.0)
    r = (z / a) ** (1.0 / b)
    return np.where(dbz >= min_dbz, r, 0.0).astype(np.float32)


def rate_to_dbz(rate: np.ndarray, a: float = 200.0, b: float = 1.6, min_rate: float = 0.1) -> np.ndarray:
    """Inverse Marshall-Palmer. Rates below min_rate (0.1 mm/h ~ 8.6 dBZ) map to 0 dBZ = no echo."""
    rate = np.nan_to_num(np.asarray(rate, dtype=np.float32), nan=0.0)
    out = 10.0 * np.log10(a * np.maximum(rate, 1e-3) ** b)
    return np.where(rate >= min_rate, out, 0.0).astype(np.float32)


def canon(dbz: np.ndarray, min_dbz: float = 10.0) -> np.ndarray:
    """Canonical verification field: echoes below min_dbz set to 0, so methods that work in rain rate
    (which discards < 10 dBZ) and methods that work in dBZ are scored on the same quantity."""
    dbz = np.nan_to_num(np.asarray(dbz, dtype=np.float32), nan=0.0)
    return np.where(dbz >= min_dbz, dbz, 0.0).astype(np.float32)


# --------------------------------------------------------------------------- gauges
def load_gauges() -> pd.DataFrame:
    """Gauge table with columns t_local (end of 10-min interval), t_utc (frame time whose
    10-min *following* interval it covers), station, rain (mm/10min). Blanks dropped."""
    g = pd.read_parquet(GAUGE_PARQUET)
    g = g.dropna(subset=["rain"])
    g = g.rename(columns={"t": "t_local"})
    # Interval [t_local-10min, t_local] in local time == [t_utc, t_utc+10min] in UTC.
    g["t_utc"] = g["t_local"] - LOCAL_OFFSET - STEP
    return g[["t_utc", "t_local", "station", "rain"]].reset_index(drop=True)


def gauge_matrix(index: pd.DataFrame) -> pd.DataFrame:
    """Gauge observations (mm/10min) aligned to the radar index: rows = frames in `index`,
    columns = station. Gauge interval [t_utc, t_utc+10min] is matched to the radar frame at t_utc."""
    g = load_gauges()
    wide = g.pivot_table(index="t_utc", columns="station", values="rain")
    return wide.reindex(index["t"].to_numpy())


# --------------------------------------------------------------------------- splits
TRAIN_YEARS = (2020, 2021)
VAL_YEAR, VAL_STRIDE = 2022, 5
TEST_YEAR, TEST_STRIDE = 2023, 4


def split_starts(index: pd.DataFrame, n_in: int = 4, n_out: int = 12):
    """Common protocol for every method: train 2020-21, select on 2022 (every 5th sequence),
    test on 2023 (every 4th sequence). Returns dict of position arrays into `index`."""
    starts = sequence_starts(index, n_in, n_out)
    year = index["t"].dt.year.to_numpy()[starts]
    return dict(train=starts[np.isin(year, TRAIN_YEARS)],
                val=starts[year == VAL_YEAR][::VAL_STRIDE],
                test=starts[year == TEST_YEAR][::TEST_STRIDE])
