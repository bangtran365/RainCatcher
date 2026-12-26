"""Shared helpers: quantile mapping, dihedral transforms, losses, and a scorer on the GPU for the validation set.

- quantile mapping (fit_qm, apply_qm): amplitude recalibration fitted on validation predictions, one map per lead time.
- dihedral:     the 8 symmetries of the square grid (valid augmentation: the grid is radar-centred).
- GpuAcc:       contingency counts + MAE on the GPU (same semantics as contingency.Accumulator on canon fields).
- losses:       base (intensity-weighted MSE + 0.5 MAE) and soft-CSI.
For the Nha Be ablation scripts (scripts/nhabe_ablation) only:
- inputs_for:   build n_in input frames that END at the protocol's input end (s + 4), replicate-padding at run starts,
                so models with a longer context are scored on exactly the same test/val targets.
- load_member:  find a checkpoint by tag in results/imp/<tag> or results/cmp/<model>.
"""
from __future__ import annotations
import json, pathlib
import numpy as np, torch
from .unet import DBZ_MAX

N_IN_REF = 4  # the protocol's input length; every variant is scored on targets s+4 .. s+15


def inputs_for(frames, run, starts, n_in, n_in_ref=N_IN_REF):
    """frames (N,H,W), run (N,) run ids, starts (B,) protocol starts -> (B, n_in, H, W)."""
    starts = np.asarray(starts); end = starts + n_in_ref
    idx = end[:, None] - n_in + np.arange(n_in)[None]
    idx = np.maximum(idx, 0)
    same = run[idx] == run[end - 1][:, None]
    first = idx[np.arange(len(starts)), same.argmax(1)]
    idx = np.where(same, idx, first[:, None])
    return frames[idx]


def dihedral(x, k, flip):
    x = torch.rot90(x, k, (2, 3))
    return x.flip(3) if flip else x


class GpuAcc:
    def __init__(self, n_lead, thresholds=(20, 30, 40), dev="cuda"):
        self.thr = list(thresholds)
        self.counts = torch.zeros(n_lead, len(self.thr), 3, dtype=torch.float64, device=dev)  # hits, miss, fa
        self.abs_err = torch.zeros(n_lead, dtype=torch.float64, device=dev); self.n_px = 0.0

    def update(self, p, y, mask):
        """p, y: (B, T, H, W) dBZ (uncanonised ok), mask (1,1,H,W) bool."""
        m = mask.bool(); p = torch.where(p < 10, 0.0, p); y = torch.where(y < 10, 0.0, y)
        for j, t in enumerate(self.thr):
            pb = (p >= t) & m; ob = (y >= t) & m
            self.counts[:, j, 0] += (pb & ob).sum((0, 2, 3)); self.counts[:, j, 1] += (~pb & ob).sum((0, 2, 3))
            self.counts[:, j, 2] += (pb & ~ob).sum((0, 2, 3))
        self.abs_err += ((p - y).abs() * m).sum((0, 2, 3)); self.n_px += p.shape[0] * m.sum().item()

    def table(self):
        import pandas as pd
        c = self.counts.cpu().numpy(); rows = []
        for k in range(c.shape[0]):
            for j, t in enumerate(self.thr):
                h, mi, fa = c[k, j]; rows.append(dict(lead=k + 1, thr=t, csi=h / max(h + mi + fa, 1), pod=h / max(h + mi, 1), far=fa / max(h + fa, 1)))
        mae = pd.DataFrame(dict(lead=np.arange(1, c.shape[0] + 1), mae=self.abs_err.cpu().numpy() / max(self.n_px, 1)))
        return pd.DataFrame(rows), mae


# ----------------------------------------------------------------------------- losses (normalised units, dBZ/65)
def base_loss(pred, target, mask):
    w = (1.0 + 4.0 * target) * mask
    return (w * ((pred - target) ** 2 + 0.5 * (pred - target).abs())).sum() / (w.sum() * pred.shape[1] / mask.sum() + 1e-6)


def soft_csi_loss(pred, target, mask, thresholds=(20, 30, 40), tau_dbz=2.0):
    tot = 0.0
    for t in thresholds:
        tn = t / DBZ_MAX; p = torch.sigmoid((pred - tn) / (tau_dbz / DBZ_MAX)); y = (target >= tn).float()
        inter = (p * y * mask).sum((1, 2, 3)); union = ((p + y - p * y) * mask).sum((1, 2, 3))
        tot = tot + (1.0 - (inter + 1.0) / (union + 1.0)).mean()
    return tot / len(thresholds)


def make_loss(kind: str, lam: float = 100.0):
    if kind == "base":
        return base_loss
    if kind == "csi":
        return lambda p, t, m: base_loss(p, t, m) + lam * soft_csi_loss(p, t, m)
    if kind == "w16":  # stronger intensity weighting
        def f(pred, target, mask):
            w = (1.0 + 16.0 * target) * mask
            return (w * ((pred - target) ** 2 + 0.5 * (pred - target).abs())).sum() / (w.sum() * pred.shape[1] / mask.sum() + 1e-6)
        return f
    raise ValueError(kind)


# ----------------------------------------------------------------------------- quantile mapping
Q = np.concatenate([np.linspace(0, 0.99, 991), np.linspace(0.9901, 1.0, 100)])


def fit_qm(pred_vals, obs_vals):
    """pred_vals, obs_vals: 1-D arrays (one lead). Returns (pq, oq) with pq strictly increasing."""
    pq = np.quantile(pred_vals, Q); oq = np.quantile(obs_vals, Q)
    pq = np.maximum.accumulate(pq) + np.arange(len(Q)) * 1e-6
    return pq.astype(np.float32), np.maximum.accumulate(oq).astype(np.float32)


def apply_qm(x, pq, oq):
    return np.interp(x, pq, oq, left=0.0, right=float(oq[-1])).astype(np.float32)


# ----------------------------------------------------------------------------- checkpoints
def load_member(tag: str):
    """Return (model_name, n_in, ckpt_path, meta) for a tag in results/imp or a model name in results/cmp."""
    for root in (pathlib.Path("results/imp") / tag, pathlib.Path("results/cmp") / tag):
        if (root / "best.pt").exists():
            meta = json.load(open(root / "meta.json")) if (root / "meta.json").exists() else {}
            return meta.get("model", tag), int(meta.get("n_in", N_IN_REF)), root / "best.pt", meta
    raise FileNotFoundError(tag)
