"""Shared helpers for the manuscript analysis: loading score files, day-block bootstrap, histogram-based operating points.

Score files come from two places:
  results/<ds>/score/<name>.npz                  the project's scorer (scripts/score.py, score_pysteps.py)
  analysis/out/<ds>__<v>.npz     the decoding study (analysis/decoding_study.py)
Both hold per-sequence statistics (see raincatcher/verification.py), so one bootstrap serves both.
"""
from __future__ import annotations
import sys, pathlib, json, functools
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent                       # code folder (raincatcher/, scripts/, results/)
sys.path.insert(0, str(ROOT))
from raincatcher.verification import summarize, bootstrap, ci, reliability, auc, PGRID  # noqa: E402

OUT = HERE / "out"
TAB = ROOT / "tables"
DATASETS = ("nhabe", "sevir", "taasrad")
DSNAME = dict(nhabe="Nha Be", sevir="SEVIR", taasrad="TAASRAD19")
OURS = dict(nhabe="v3_cls_e32", sevir="v4_cls", taasrad="v4_cls")
THR = dict(nhabe=(20.0, 30.0, 40.0), sevir=(16.0, 74.0, 133.0, 181.0), taasrad=(20.0, 30.0, 40.0))   # exceedance-head thresholds
LMH = dict(nhabe=(20.0, 30.0, 40.0), sevir=(16.0, 74.0, 133.0), taasrad=(20.0, 30.0, 40.0))          # light / middle / heavy used in tables
UNIT = dict(nhabe="dBZ", sevir="VIL", taasrad="dBZ")
N_BOOT = 1000
LEADS = np.arange(1, 13) * 10


def thr_label(ds, t, short=False):
    return (f"VIL {t:g}" if not short else f"{t:g}") if ds == "sevir" else (f"{t:g} dBZ" if not short else f"{t:g}")


@functools.lru_cache(maxsize=None)
def load(ds, name):
    """name: project score name (e.g. 'unet', 'sprog', '<ours>__cls_qm_tta') or a decoding-study variant prefixed with '@' (e.g. '@comp_b1')."""
    f = OUT / f"{ds}__{name[1:]}.npz" if name.startswith("@") else ROOT / "results" / ds / "score" / f"{name}.npz"
    return dict(np.load(f))


def ours(ds, suffix="__cls_qm_tta"):
    return load(ds, OURS[ds] + suffix)


@functools.lru_cache(maxsize=None)
def hist(ds):
    return dict(np.load(OUT / f"{ds}__hist.npz"))


def day_draws(days, n_boot=N_BOOT, seed=0):
    """Per-DAY integer weights (n_boot, D), identical draws to raincatcher.verification.day_weights (which returns them per sequence)."""
    u, inv = np.unique(days, return_inverse=True); rng = np.random.default_rng(seed); D = len(u)
    draws = rng.integers(0, D, size=(n_boot, D)); w = np.stack([np.bincount(d, minlength=D) for d in draws])
    return u, inv, w


@functools.lru_cache(maxsize=None)
def weights(ds):
    """(udays, per-day weights (n_boot, D), per-sequence weights (n_boot, N)) for the test set of ds."""
    days = ours(ds)["day"]; u, inv, w = day_draws(days)
    return u, w, w[:, inv]


_BOOT = {}   # (id(score dict), id(weights), statistic) -> bootstrap samples; the dicts from load() and the weights from weights() are cached, so ids are stable


def tidx(res, t):
    return list(np.round(res["thr"], 1)).index(round(float(t), 1))


def stat(res, name, lead, t=None, W=None):
    """Point value (W None) or bootstrap samples (n_boot,) of csi|pod|far|bias at (lead index, threshold) or mae at lead index."""
    if W is None:
        s = summarize(res); return float(s[name][lead] if name == "mae" else s[name][lead, tidx(res, t)])
    key = (id(res), id(W), name)
    if key not in _BOOT: _BOOT[key] = bootstrap(res, W, name)
    b = _BOOT[key]; return b[:, lead] if name == "mae" else b[:, lead, tidx(res, t)]


def val_ci(res, name, lead, t=None, ds=None):
    v = stat(res, name, lead, t); lo, hi = ci(stat(res, name, lead, t, weights(ds)[2])); return v, float(lo), float(hi)


def paired(res_a, res_b, name, lead, t=None, ds=None):
    """a - b: point difference, 95 % CI, and whether the CI excludes zero."""
    W = weights(ds)[2]; d = stat(res_a, name, lead, t, W) - stat(res_b, name, lead, t, W); lo, hi = ci(d)
    return stat(res_a, name, lead, t) - stat(res_b, name, lead, t), float(lo), float(hi), bool(lo > 0 or hi < 0)


# ----------------------------------------------------------------------------- histogram-based operating points
def tail(a, axis=-1):
    """Counts at or above each bin edge: out[..., e] = sum of a[..., e:], with one extra trailing zero (edge = number of bins)."""
    c = np.flip(np.cumsum(np.flip(a, axis), axis), axis)
    return np.concatenate([c, np.zeros_like(np.take(c, [0], axis))], axis)


def roc_from_p(hp):
    """hp (..., NP, 2) [neg, pos] -> hits (..., NP+1), false alarms (..., NP+1) for the decision p >= e/NP, and n_obs (...)."""
    H = tail(hp[..., 1].astype(np.float64)); F = tail(hp[..., 0].astype(np.float64)); return H, F, H[..., 0]


def roc_from_r(hr, k):
    """hr (..., NR, K+1) value-by-observed-band histogram -> hits, false alarms (..., NR+1) for value >= e*RW against the event band > k (k = 0-based threshold index)."""
    pos = hr[..., k + 1:].sum(-1).astype(np.float64); neg = hr[..., : k + 1].sum(-1).astype(np.float64)
    H = tail(pos); F = tail(neg); return H, F, H[..., 0]


def scores(H, F, n):
    """CSI, frequency bias, POD, success ratio from hits, false alarms and the number of observed events."""
    n = np.asarray(n)[..., None] if np.ndim(H) > np.ndim(n) else n
    with np.errstate(divide="ignore", invalid="ignore"):
        return H / np.maximum(n + F, 1), (H + F) / np.maximum(n, 1), H / np.maximum(n, 1), np.where(H + F > 0, H / np.maximum(H + F, 1), np.nan)
