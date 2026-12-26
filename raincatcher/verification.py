"""Verification with per-sequence statistics: the scores of the paper.

Per-SEQUENCE statistics are kept so that confidence intervals can be computed by day-block bootstrap afterwards:
- contingency counts (hits, misses, false alarms) per lead and threshold; thresholds in the field's own units
  (dBZ for radar reflectivity, encoded VIL for SEVIR); rain-rate thresholds are expressed as the equivalent dBZ
  (Marshall-Palmer) so one list covers both "dBZ" and "mm/h" reporting;
- FSS numerator/denominator per lead, threshold and neighbourhood scale (box fractions via integral images);
- MAE sums per lead;
- for probabilistic forecasts (classifier heads, STEPS ensembles): Brier sums per sequence, reliability bins and
  ROC counts (aggregated).
Everything runs in torch on any device (GPU for the deep models, 1-thread CPU inside pySTEPS pool workers).

day_weights() and bootstrap(): resample DAYS with replacement (blocks of dependent sequences), identical draws for every method
so that paired differences and their CIs are available.
"""
from __future__ import annotations
import numpy as np, torch, torch.nn.functional as F

FSS_SCALES = (1, 3, 5, 9, 17, 33)   # pixels (~1, 3, 5, 8, 15, 30 km at 0.9 km/px)
REL_BINS = 10
PGRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


def rate_thr_dbz(r, a=200.0, b=1.6):
    """mm/h -> dBZ (Marshall-Palmer)."""
    return 10.0 * np.log10(a * r ** b)


def box_sum(x, n):
    """Sum over an n x n box (n odd, zero padded) for every pixel; x (B,C,H,W). Integral-image, O(HW)."""
    if n == 1: return x
    r = n // 2; p = F.pad(x, (r + 1, r, r + 1, r)).cumsum(-1).cumsum(-2)
    H, W = x.shape[-2:]
    return p[..., n:n + H, n:n + W] - p[..., :H, n:n + W] - p[..., n:n + H, :W] + p[..., :H, :W]


class SeqAcc:
    """Per-sequence verification accumulator.

    thr:       thresholds (field units) for CSI/FSS;  prob_thr: thresholds the probability field refers to (subset of thr)
    scales:    FSS neighbourhood sizes (px);  floor: values below it are set to 0 before scoring (10 dBZ canon; 0 = off)
    update(p, y, mask, prob=None): p, y (B,L,H,W); mask (1,1,H,W) or (B,1,H,W) bool; prob (B,Tp,L,H,W) in [0,1].
    result(): dict of numpy arrays (N = number of sequences seen).
    """
    def __init__(self, n_lead, thr, scales=FSS_SCALES, prob_thr=(), floor=10.0, dev="cpu"):
        self.L, self.thr, self.scales, self.pthr, self.floor, self.dev = n_lead, [float(t) for t in thr], list(scales), [float(t) for t in prob_thr], floor, dev
        self.counts, self.fss, self.abs_err, self.n_px, self.brier, self.mom = [], [], [], [], [], []
        T, Tp = len(self.thr), len(self.pthr)
        self.rel = torch.zeros(Tp, n_lead, REL_BINS, 2, dtype=torch.float64, device=dev)       # [n forecasts, n observed]
        self.roc = torch.zeros(Tp, n_lead, len(PGRID), 2, dtype=torch.float64, device=dev)      # [hits, false alarms] at p >= PGRID
        self.pg = torch.tensor(PGRID, device=dev, dtype=torch.float32)

    @torch.no_grad()
    def update(self, p, y, mask, prob=None):
        p = p.to(self.dev).float(); y = y.to(self.dev).float(); m = mask.to(self.dev).bool()
        if self.floor > 0: p = torch.where(p < self.floor, 0.0, p); y = torch.where(y < self.floor, 0.0, y)
        B = p.shape[0]; cnt = torch.zeros(B, self.L, len(self.thr), 3, dtype=torch.float64, device=self.dev)
        fss = torch.zeros(B, self.L, len(self.thr), len(self.scales), 2, dtype=torch.float64, device=self.dev)
        for j, t in enumerate(self.thr):
            pb = (p >= t) & m; ob = (y >= t) & m
            cnt[:, :, j, 0] = (pb & ob).sum((2, 3)); cnt[:, :, j, 1] = (~pb & ob).sum((2, 3)); cnt[:, :, j, 2] = (pb & ~ob).sum((2, 3))
            pf, of = pb.float(), ob.float()  # float32 is exact for these integer-valued box sums (<= H*W < 2^24); float64 is 64x slower on consumer GPUs
            for s, n in enumerate(self.scales):
                Pf, Po = box_sum(pf, n), box_sum(of, n)
                fss[:, :, j, s, 0] = ((Pf - Po) ** 2).sum((2, 3), dtype=torch.float64); fss[:, :, j, s, 1] = (Pf ** 2 + Po ** 2).sum((2, 3), dtype=torch.float64)
        self.counts.append(cnt.cpu()); self.fss.append(fss.cpu())
        self.abs_err.append(((p - y).abs() * m).sum((2, 3), dtype=torch.float64).cpu()); self.n_px.append((m.expand(B, -1, -1, -1).sum((1, 2, 3)) if m.shape[1] == 1 else m.expand(B, -1, -1, -1).sum((2, 3))).double().cpu())   # (B,) or, mask per lead, (B, L)
        pd_, yd = p * m, y * m  # moment sums for Pearson r and R^2: sum p, sum y, sum p^2, sum y^2, sum p*y (masked); float32 products, float64 sums
        self.mom.append(torch.stack([pd_.sum((2, 3), dtype=torch.float64), yd.sum((2, 3), dtype=torch.float64), (pd_ ** 2).sum((2, 3), dtype=torch.float64), (yd ** 2).sum((2, 3), dtype=torch.float64), (pd_ * yd).sum((2, 3), dtype=torch.float64)], -1).cpu())
        if prob is not None and self.pthr:
            prob = prob.to(self.dev).float(); br = torch.zeros(B, len(self.pthr), self.L, dtype=torch.float64, device=self.dev)
            for j, t in enumerate(self.pthr):
                ob = ((y >= t) & m).float(); pr = prob[:, j]; mm = m.expand_as(pr)
                br[:, j] = (((pr - ob) ** 2) * mm).sum((2, 3), dtype=torch.float64)
                b = (pr * REL_BINS).long().clamp(0, REL_BINS - 1)
                for k in range(self.L):
                    bk = b[:, k][mm[:, k]]; ok = ob[:, k][mm[:, k]]
                    self.rel[j, k, :, 0] += torch.bincount(bk, minlength=REL_BINS).double(); self.rel[j, k, :, 1] += torch.bincount(bk, weights=ok, minlength=REL_BINS).double()
                for i, q in enumerate(self.pg):
                    pb = (pr >= q) & mm; self.roc[j, :, i, 0] += (pb & (ob > 0.5)).sum((0, 2, 3)); self.roc[j, :, i, 1] += (pb & (ob < 0.5)).sum((0, 2, 3))
            self.brier.append(br.cpu())

    def result(self):
        out = dict(thr=np.array(self.thr), scales=np.array(self.scales), prob_thr=np.array(self.pthr), floor=self.floor,
                   counts=torch.cat(self.counts).numpy(), fss=torch.cat(self.fss).numpy(), abs_err=torch.cat(self.abs_err).numpy(), n_px=torch.cat(self.n_px).numpy(), mom=torch.cat(self.mom).numpy())
        if self.brier: out.update(brier=torch.cat(self.brier).numpy(), rel=self.rel.cpu().numpy(), roc=self.roc.cpu().numpy())
        return out

    @staticmethod
    def merge(results):
        """Concatenate per-sequence arrays from several SeqAcc.result() dicts (same thresholds); sums aggregated ones."""
        out = dict(results[0]);
        for k in ("counts", "fss", "abs_err", "n_px", "brier", "mom"):
            if k in results[0]: out[k] = np.concatenate([r[k] for r in results])
        for k in ("rel", "roc"):
            if k in results[0]: out[k] = sum(r[k] for r in results)
        return out


# ----------------------------------------------------------------------------- scores from per-sequence arrays
def csi_from_counts(c):
    """c (..., 3) [hits, miss, fa] -> CSI."""
    return c[..., 0] / np.maximum(c[..., 0] + c[..., 1] + c[..., 2], 1)


def summarize(res, w=None):
    """Aggregate (optionally weighted by w (N,)) -> dict csi (L,T), pod, far, bias, fss (L,T,S), mae (L,)."""
    w = np.ones(len(res["counts"])) if w is None else w
    c = np.tensordot(w, res["counts"], 1); f = np.tensordot(w, res["fss"], 1); ae = w @ res["abs_err"]; npx = w @ res["n_px"]
    h, mi, fa = c[..., 0], c[..., 1], c[..., 2]
    out = dict(csi=h / np.maximum(h + mi + fa, 1), pod=h / np.maximum(h + mi, 1), far=fa / np.maximum(h + fa, 1), bias=(h + fa) / np.maximum(h + mi, 1),
               fss=1 - f[..., 0] / np.maximum(f[..., 1], 1e-9), mae=ae / np.maximum(npx, 1))
    if "brier" in res:
        out["brier"] = (np.tensordot(w, res["brier"], 1) / np.maximum(npx, 1))  # (Tp, L), mean over masked pixels
    if "mom" in res:
        out["r"], out["r2"] = _r_r2(np.tensordot(w, res["mom"], 1), npx)
    return out


def _r_r2(M, n):
    """M (..., 5) = [sum p, sum y, sum p^2, sum y^2, sum p*y] over n masked pixels -> Pearson r and R^2 = 1 - MSE / Var(obs)."""
    sp, sy, spp, syy, spy = [M[..., i] for i in range(5)]
    vp = spp - sp ** 2 / n; vy = syy - sy ** 2 / n; cov = spy - sp * sy / n
    r = cov / np.sqrt(np.maximum(vp * vy, 1e-12)); r2 = 1 - (spp - 2 * spy + syy) / np.maximum(vy, 1e-12)
    return r, r2


def reliability(res):
    """-> bins centres (B,), forecast frequency (Tp,L,B), observed frequency (Tp,L,B) (nan where empty)."""
    r = res["rel"]; n = r[..., 0]; o = r[..., 1]
    return (np.arange(REL_BINS) + 0.5) / REL_BINS, n / np.maximum(n.sum(-1, keepdims=True), 1), np.where(n > 0, o / np.maximum(n, 1), np.nan)


def auc(res):
    """ROC area per (Tp, L) from the hit/false-alarm counts at the PGRID thresholds (trapezoid, with the (0,0) and (1,1) ends)."""
    c = res["counts"]; thr = list(res["thr"]); tot = c.sum(0)  # (L,T,3)
    out = np.zeros(res["roc"].shape[:2])
    for j, t in enumerate(res["prob_thr"]):
        jt = thr.index(float(t)); n_obs = tot[:, jt, 0] + tot[:, jt, 1]; n_no = res["n_px"].sum(0) - n_obs
        pod = res["roc"][j, :, :, 0] / np.maximum(n_obs[:, None], 1); pofd = res["roc"][j, :, :, 1] / np.maximum(n_no[:, None], 1)
        x = np.concatenate([np.ones((pod.shape[0], 1)), pofd, np.zeros((pod.shape[0], 1))], 1); y = np.concatenate([np.ones((pod.shape[0], 1)), pod, np.zeros((pod.shape[0], 1))], 1)
        out[j] = -np.trapezoid(y, x, axis=1)
    return out


# ----------------------------------------------------------------------------- day-block bootstrap
def day_weights(days, n_boot=1000, seed=0):
    """days (N,) day id per sequence -> integer weights (n_boot, N): each row is one resample of the DAYS with replacement."""
    u, inv = np.unique(days, return_inverse=True); rng = np.random.default_rng(seed); D = len(u)
    draws = rng.integers(0, D, size=(n_boot, D)); w = np.stack([np.bincount(d, minlength=D) for d in draws])  # (n_boot, D)
    return w[:, inv]


def bootstrap(res, W, stat="csi"):
    """Bootstrap distribution of a summary statistic. W (n_boot, N) weights -> array (n_boot, ...)."""
    c = res["counts"] if stat in ("csi", "pod", "far", "bias") else res["fss"] if stat == "fss" else None
    npx = np.maximum(W @ res["n_px"], 1); per_lead = npx.ndim == 2          # (n_boot,) or (n_boot, L)
    if stat == "mae":
        return (W @ res["abs_err"]) / (npx if per_lead else npx[:, None])
    if stat == "brier":
        return np.tensordot(W, res["brier"], 1) / (npx[:, None, :] if per_lead else npx[:, None, None])
    if stat in ("r", "r2"):
        r, r2 = _r_r2(np.tensordot(W, res["mom"], 1), npx if per_lead else npx[:, None]); return r if stat == "r" else r2
    a = np.tensordot(W, c, 1)
    if stat == "csi": return a[..., 0] / np.maximum(a[..., 0] + a[..., 1] + a[..., 2], 1)
    if stat == "pod": return a[..., 0] / np.maximum(a[..., 0] + a[..., 1], 1)
    if stat == "far": return a[..., 2] / np.maximum(a[..., 0] + a[..., 2], 1)
    if stat == "bias": return (a[..., 0] + a[..., 2]) / np.maximum(a[..., 0] + a[..., 1], 1)
    if stat == "fss": return 1 - a[..., 0] / np.maximum(a[..., 1], 1e-9)
    raise ValueError(stat)


def ci(samples, level=0.95, axis=0):
    lo, hi = np.percentile(samples, [50 * (1 - level), 50 * (1 + level)], axis=axis)
    return lo, hi
