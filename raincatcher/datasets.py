"""Uniform access to the three benchmark datasets.

  nhabe     Nha Be radar, HCMC (this project): dBZ, 330x330 @ 0.9 km, 10 min, 2020-2023 (RainCatcher_data/nhabe, float32 in RAM)
  sevir     SEVIR VIL (Veillette et al. 2020): encoded VIL 0-255, 384x384 @ 1 km, 5 min -> every 2nd frame = 10 min,
            20,393 four-hour events 2017-2019 (RainCatcher_data/sevir/raw -> RainCatcher_data/sevir/sevir_vil10.npy uint8, built by scripts/prepare_data.py)
  taasrad   TAASRAD19 (Franch et al. 2020): max reflectivity dBZ, 480x480 @ 0.5 km -> 2x2 block mean in Z = 240x240 @ 1 km,
            5 min -> 10 min, 1,732 rain sequences 2010-2019 (RainCatcher_data/taasrad19/raw -> RainCatcher_data/taasrad19/taasrad_dbz10.npy uint8)

Same task everywhere: 4 frames in -> 12 frames out at 10-min cadence (10-120 min). Same split logic everywhere:
train years (all sequences) + the non-validation days of the hold-out year; validation = every 5th of the days of the hold-out year
that have data (epoch selection, quantile mapping and p* fitting); test = the test year, every `test_stride`-th sequence
(offset 0; offset 2 = untouched CONFIRM set). Day ids are kept for the day-block bootstrap.
"""
from __future__ import annotations
import dataclasses, json, os, pathlib
import numpy as np, pandas as pd
from . import nhabe as nb

ROOT = nb.ROOT; DATA = nb.DATA_DIR
DIR = dict(nhabe=nb.NHABE_DIR, sevir=DATA / "sevir", taasrad=DATA / "taasrad19")   # one data folder per dataset
RAW = dict(sevir=DIR["sevir"] / "raw", taasrad=DIR["taasrad"] / "raw")            # original archives (only for scripts/prepare_data.py)
N_IN, N_OUT = 4, 12
MM_H = (0.5, 2.0, 5.0, 10.0, 20.0)                      # rain-rate thresholds reported next to the dBZ ones
MM_H_DBZ = tuple(round(10 * np.log10(200 * r ** 1.6), 1) for r in MM_H)   # 18.2, 27.8, 34.2, 39.0, 43.8 dBZ (Marshall-Palmer)


@dataclasses.dataclass
class Spec:
    name: str
    H: int
    W: int
    vmax: float
    floor: float                       # canon floor (values below -> 0 before scoring)
    thr: tuple                         # classifier-head / p* thresholds (field units)
    thr_score: tuple                   # all thresholds scored (CSI, FSS)
    thr_label: dict                    # threshold -> label for tables
    train_years: tuple
    hold_year: int
    test_year: int
    test_stride: int
    km_per_px: float
    epoch_size: int | None = None      # random subset of training sequences per epoch (None = all)
    train_stride: int = 1              # stride between training sequence starts
    val_stride: int = 1
    units: str = "dBZ"

    @property
    def wet_thr(self): return self.thr[0]


def _spec(name):
    if name == "nhabe":
        return Spec("nhabe", 330, 330, 65.0, 10.0, (20.0, 30.0, 40.0), tuple(sorted(set((20.0, 30.0, 40.0) + MM_H_DBZ))),
                    {**{t: f"{t:g} dBZ" for t in (20.0, 30.0, 40.0)}, **{d: f"{r:g} mm/h" for r, d in zip(MM_H, MM_H_DBZ)}},
                    (2020, 2021), 2022, 2023, 4, 0.9)
    if name == "taasrad":
        return Spec("taasrad", 240, 240, 65.0, 10.0, (20.0, 30.0, 40.0), tuple(sorted(set((20.0, 30.0, 40.0) + MM_H_DBZ))),
                    {**{t: f"{t:g} dBZ" for t in (20.0, 30.0, 40.0)}, **{d: f"{r:g} mm/h" for r, d in zip(MM_H, MM_H_DBZ)}},
                    (2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017), 2018, 2019, 12, 1.0, epoch_size=14000, train_stride=3, val_stride=3)
    if name == "sevir":
        thr = (16.0, 74.0, 133.0, 160.0, 181.0, 219.0)
        return Spec("sevir", 384, 384, 255.0, 0.0, (16.0, 74.0, 133.0, 181.0), thr, {t: f"VIL {t:g}" for t in thr},
                    (2017,), 2018, 2019, 4, 1.0, epoch_size=14000, train_stride=3, val_stride=9, units="VIL")
    raise KeyError(name)


# ----------------------------------------------------------------------------- SEVIR VIL encoding
def vil_decode(v):
    """Encoded 0-255 -> kg/m^2 (SEVIR README)."""
    v = np.asarray(v, np.float32); out = np.where(v <= 5, 0.0, np.where(v <= 18, (v - 2) / 90.66, np.exp((v - 83.9) / 38.9)))
    return out.astype(np.float32)


def vil_encode(kg):
    kg = np.maximum(np.asarray(kg, np.float32), 0)
    out = np.where(kg <= 0.0, 0.0, np.where(kg <= 0.1765, kg * 90.66 + 2, 38.9 * np.log(np.maximum(kg, 1e-6)) + 83.9))
    return np.clip(out, 0, 254).astype(np.float32)


# ----------------------------------------------------------------------------- generic helpers
def sequence_starts(run, n=N_IN + N_OUT):
    """run (N,) ids of consecutive-frame runs (frames inside a run are 10 min apart) -> starts of complete n-frame windows."""
    N = len(run); ok = np.zeros(N, bool)
    if N >= n: ok[: N - n + 1] = run[: N - n + 1] == run[n - 1:]
    return np.flatnonzero(ok)


def holdout_split(index, hold_year, n=N_IN + N_OUT, stride_tr=1, stride_va=1):
    """Every 5th of the days of the hold-out year that have data -> validation (all windows that start on such a day);
    other days -> extra training windows whose first and last frame are not on a validation day. A validation window that
    runs past midnight can therefore share frames with training windows (this occurs on SEVIR, see docs/DATA.md).
    Returns (va, tr_hold) as positions into `index`."""
    day = index["day"].to_numpy(); year = index["year"].to_numpy(); run = index["run"].to_numpy()
    days = np.unique(day[year == hold_year]); vdays = set(days[::5]); isval = np.isin(day, list(vdays))
    st = sequence_starts(run, n); inyear = year[st] == hold_year
    va = st[inyear & isval[st]][::stride_va]
    tr = st[inyear & ~isval[st] & ~isval[st + n - 1]][::stride_tr]
    return va, tr


SEVIR_MISSING_FILE = DIR["sevir"] / "sevir_missing255.npz"        # written by scripts/prepare_data.py (modes sevir and sevir_missing)
_MISSING = None


def _missing_store():
    """{row of sevir_vil10.npy: packed image (384*384 bits) of the pixels that held the missing-data code 255}.
    Read from SEVIR_MISSING_FILE, or from the file named by the environment variable SEVIR_MISSING. SEVIR_MISSING=off returns
    None: missing pixels are then scored as observed zeros, the rule of all runs before 2026-12-20."""
    global _MISSING
    if _MISSING is None:
        f = os.environ.get("SEVIR_MISSING", str(SEVIR_MISSING_FILE))
        if f.lower() == "off": _MISSING = False
        else:
            if not pathlib.Path(f).exists():
                raise FileNotFoundError(f"{f} not found: build it with 'python scripts/prepare_data.py sevir_missing' "
                                        "(or set SEVIR_MISSING=off to score missing pixels as zeros, the old rule)")
            z = np.load(f); _MISSING = {int(r): b for r, b in zip(z["rows"], z["bits"])}
    return _MISSING if _MISSING is not False else None


def valid_tensor(v):
    """target_valid() result -> tensor for a DataLoader batch (an empty tensor stands for 'no information')."""
    import torch
    return torch.zeros(0, dtype=torch.bool) if v is None else torch.from_numpy(v)


def score_mask(mask, v):
    """static mask (1,1,H,W) and a batch of valid-target masks (B,N_OUT,H,W) (or an empty tensor) -> bool mask for scoring."""
    m = mask.bool()
    return m if v is None or v.numel() == 0 else m & v.to(m.device).bool()


class Dataset:
    def __init__(self, name, train_years=None, hold_year=None, test_year=None):
        self.spec = _spec(name)
        if train_years: self.spec.train_years = tuple(train_years)
        if hold_year: self.spec.hold_year = int(hold_year)
        if test_year: self.spec.test_year = int(test_year)
        self.name = name

    # -- index: one row per frame: t (UTC), run, day, year  (+ file/key for nhabe; event for sevir)
    def index(self) -> pd.DataFrame:
        if self.name == "nhabe":
            idx = nb.build_index(); idx["run"] = nb.consecutive_runs(idx)
        else:
            idx = pd.read_parquet(DIR[self.name] / f"{self.name}_index.parquet")
        idx["year"] = idx["t"].dt.year; idx["day"] = (idx["t"].dt.normalize() - pd.Timestamp("2000-01-01")).dt.days.astype(np.int32)
        idx["row"] = np.arange(len(idx))                     # row of the frame in the stored array (kept by frames())
        return idx

    def target_valid(self, sub, s):
        """(N_OUT, H, W) bool: False where the observation of a target frame of the window starting at position s of sub is
        missing (SEVIR code 255, stored as 0 in the frame array). Every score and every fit on the validation set leaves these
        pixels out. None for the other datasets (no missing-data code), and for SEVIR with SEVIR_MISSING=off."""
        st = _missing_store() if self.name == "sevir" else None
        if st is None: return None
        rows = sub["row"].to_numpy()[s + N_IN: s + N_IN + N_OUT]; H, W = self.spec.H, self.spec.W
        v = np.ones((N_OUT, H, W), bool)
        for k, r in enumerate(rows):
            b = st.get(int(r))
            if b is not None: v[k] = ~np.unpackbits(b)[: H * W].reshape(H, W).astype(bool)
        return v

    # -- frames of the given years (sub-index with positions 0..n-1, array (n,H,W) float32|uint8)
    def frames(self, years, index=None):
        index = self.index() if index is None else index
        if self.name == "nhabe":
            subs, arrs = zip(*[nb.load_year(y, index) for y in years]); sub = pd.concat(subs, ignore_index=True)
            sub["run"] = nb.consecutive_runs(sub); sub["year"] = sub["t"].dt.year; sub["day"] = (sub["t"].dt.normalize() - pd.Timestamp("2000-01-01")).dt.days.astype(np.int32)
            return sub, np.concatenate(arrs)
        sel = index["year"].isin(list(years)).to_numpy(); sub = index[sel].reset_index(drop=True)
        mm = np.load(DIR[self.name] / f"{self.name}_{'vil10' if self.name == 'sevir' else 'dbz10'}.npy", mmap_mode="r")
        pos = np.flatnonzero(sel); out = np.empty((len(pos), self.spec.H, self.spec.W), np.uint8)
        for a in range(0, len(pos), 4096):  # contiguous chunks copy fast
            out[a:a + 4096] = mm[pos[a:a + 4096]]
        return sub, out

    def decode(self, a):
        """stored -> field units float32 (dBZ or encoded VIL)."""
        if self.name == "taasrad": return a.astype(np.float32) * (65.0 / 255.0) if a.dtype == np.uint8 else a.astype(np.float32)
        return a.astype(np.float32)

    def mask(self):
        if self.name == "nhabe": return nb.make_mask()
        if self.name == "sevir": return np.ones((384, 384), bool)
        return np.load(DIR["taasrad"] / "taasrad_mask.npy")

    # -- splits (positions into the frames() sub-index of the respective years)
    def train_splits(self, sub):
        """sub = frames(train_years + (hold_year,)) index -> (tr, va): training windows (train years + non-val hold-out days), validation windows."""
        s = self.spec; run = sub["run"].to_numpy(); year = sub["year"].to_numpy()
        st = sequence_starts(run); tr = st[np.isin(year[st], s.train_years)][::s.train_stride]
        va, tr_h = holdout_split(sub, s.hold_year, stride_tr=s.train_stride, stride_va=s.val_stride)
        return np.concatenate([tr, tr_h]), va

    def val_split(self, sub):
        return holdout_split(sub, self.spec.hold_year, stride_va=self.spec.val_stride)[0]

    def test_split(self, sub, confirm=False, subset=1):
        s = self.spec; st = sequence_starts(sub["run"].to_numpy()); st = st[sub["year"].to_numpy()[st] == s.test_year]
        if self.name == "sevir":  # two non-overlapping windows per 25-frame event: starts 0 and 9; every 4th event
            ev = sub["event"].to_numpy()[st]; off = st - np.searchsorted(sub["event"].to_numpy(), ev)
            keep = ((ev % s.test_stride) == (2 if confirm else 0)) & np.isin(off, [0, 9]); return st[keep][::subset]
        return st[(2 if confirm else 0)::s.test_stride][::subset]

    # -- conversions for the pySTEPS methods (positive "rate" field with a log transform)
    def to_rate(self, x):
        return vil_decode(x) if self.name == "sevir" else nb.dbz_to_rate(x)

    def from_rate(self, r):
        return vil_encode(r) if self.name == "sevir" else nb.rate_to_dbz(r)

    def results_dir(self):
        d = ROOT / "results" / self.name; d.mkdir(parents=True, exist_ok=True); return d

    def years_dict(self):
        return dict(train_years=list(self.spec.train_years), hold_year=self.spec.hold_year, test_year=self.spec.test_year)
