"""Categorical scores from pooled contingency counts (CSI, POD, FAR, HSS, frequency bias) and the MAE, per lead time and
threshold. Used by the Nha Be ablation scripts (scripts/nhabe_ablation); the scores of the main tables come from verification.py."""
from __future__ import annotations

import numpy as np


def contingency(pred: np.ndarray, obs: np.ndarray, thr: float, mask: np.ndarray | None = None):
    p = pred >= thr
    o = obs >= thr
    if mask is not None:
        p = p & mask
        o = o & mask
        valid = mask
    else:
        valid = np.ones_like(p, dtype=bool)
    hits = np.sum(p & o)
    miss = np.sum(~p & o & valid)
    fa = np.sum(p & ~o & valid)
    cn = np.sum(~p & ~o & valid)
    return hits, miss, fa, cn


def scores_from_counts(h, m, f, c) -> dict:
    h, m, f, c = map(float, (h, m, f, c))
    n = h + m + f + c
    csi = h / (h + m + f) if (h + m + f) > 0 else np.nan
    pod = h / (h + m) if (h + m) > 0 else np.nan
    far = f / (h + f) if (h + f) > 0 else np.nan
    exp = ((h + m) * (h + f) + (c + m) * (c + f)) / n if n > 0 else np.nan
    hss = (h + c - exp) / (n - exp) if n > 0 and (n - exp) > 0 else np.nan
    bias = (h + f) / (h + m) if (h + m) > 0 else np.nan
    return dict(csi=csi, pod=pod, far=far, hss=hss, bias=bias)


class Accumulator:
    """Accumulates contingency counts and MAE per lead time and threshold."""

    def __init__(self, n_lead: int, thresholds):
        self.thresholds = list(thresholds)
        self.counts = np.zeros((n_lead, len(self.thresholds), 4), dtype=np.int64)
        self.abs_err = np.zeros(n_lead)
        self.n_px = np.zeros(n_lead)

    def update(self, pred: np.ndarray, obs: np.ndarray, mask: np.ndarray):
        """pred, obs: (n_lead, H, W)."""
        for k in range(pred.shape[0]):
            for j, thr in enumerate(self.thresholds):
                self.counts[k, j] += contingency(pred[k], obs[k], thr, mask)
            d = np.abs(pred[k] - obs[k])[mask]
            self.abs_err[k] += d.sum()
            self.n_px[k] += d.size

    def table(self):
        import pandas as pd
        rows = []
        for k in range(self.counts.shape[0]):
            for j, thr in enumerate(self.thresholds):
                s = scores_from_counts(*self.counts[k, j])
                rows.append(dict(lead=k + 1, thr=thr, **s))
        df = pd.DataFrame(rows)
        mae = pd.DataFrame(dict(lead=np.arange(1, len(self.abs_err) + 1), mae=self.abs_err / np.maximum(self.n_px, 1)))
        return df, mae
