"""The RainCatcher network, its loss, and its decoding (used by scripts/train.py and scripts/score.py).

The method of the paper:
- DualHeadUNet with cfg.cls: the U-Net of unet.py with two heads, a regression head (12 lead times) and an exceedance head
          (3 x 12 logits for >= 20/30/40 dBZ, or the thresholds of the dataset) trained with BCE.
          DualHeadBackbone gives the other architectures of backbones.py the same two heads.
- total_loss(): intensity-weighted squared + absolute error of the regression head (base) + BCE of the exceedance head.
- EMA of weights; predict_fields(): mean over the 8 dihedral transforms (TTA).
- PStarAcc: CSI-optimal probability thresholds p*, fitted on the validation set. compose(): composite decoding, in which
          the exceedance head decides the events (p >= p*) and the regression head gives the intensity inside each band.

Options of the ablation on Nha Be (scripts/nhabe_ablation; Table X of the paper reports adv, tod, motion and ms). They are
not part of the method:
Input features (cfg.adv / cfg.tod):
- adv:    Farneback optical flow (px / 10 min) from the last two input frames, averaged over the last two pairs,
          and the last frame extrapolated (semi-Lagrangian, on the GPU) to all 12 leads -> 12 + 2 extra channels.
- tod:    sin/cos of local time of day and of day of year (4 constant channels).
Heads (cfg.motion / cfg.residual):
- motion: Lagrangian residual: out_k = warp(last, k*flow_fb + delta_k) + res_k (delta, res zero-initialised,
          so the network starts as the classical extrapolation and learns corrections).  Requires adv.
- residual: out_k = last + res_k (zero-init head).
Losses: +ms (multiscale: base on 4x and 16x average-pooled fields) | +csi (soft CSI).
holdout_split(): the day-level split of 2022 into validation and training days that the Nha Be ablation scripts share.
"""
from __future__ import annotations
import dataclasses, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .unet import Block, pad16, DBZ_MAX, norm
from .utils import soft_csi_loss, dihedral, N_IN_REF


def base_loss(pred, target, mask):
    """utils.base_loss, but valid for a per-sample mask (B,1,H,W) as well as a shared (1,1,H,W) one."""
    w = (1.0 + 4.0 * target) * mask; area = mask.sum() / mask.shape[0]
    return (w * ((pred - target) ** 2 + 0.5 * (pred - target).abs())).sum() / (w.sum() * pred.shape[1] / area + 1e-6)
from .nhabe import sequence_starts, LOCAL_OFFSET

N_OUT = 12
THR = (20, 30, 40)


@dataclasses.dataclass
class Cfg:
    adv: bool = False
    tod: bool = False
    cls: bool = False
    motion: bool = False
    residual: bool = False
    ch: tuple = (64, 128, 256, 512, 512)
    arch: str = "unet"            # unet (DualHeadUNet) | rainnet | smaat_unet | convlstm | predrnn | simvp | exprecast (DualHeadBackbone)
    thr: tuple = (20.0, 30.0, 40.0)  # classifier-head thresholds in field units (dataset dependent)
    vmax: float = DBZ_MAX         # normalisation constant (65 dBZ; 255 for SEVIR VIL)

    @property
    def n_cls(self):
        return len(self.thr)

    @property
    def thr_norm(self):
        return [t / self.vmax for t in self.thr]

    @property
    def in_ch(self):
        return N_IN_REF + 1 + (N_OUT + 2 if self.adv else 0) + (4 if self.tod else 0)

    @staticmethod
    def from_dict(d):
        return Cfg(**{k: (tuple(v) if k in ("ch", "thr") else v) for k, v in d.items() if k in Cfg.__dataclass_fields__})


# ----------------------------------------------------------------------------- day-level 2022 hold-out
def holdout_split(index, year, n_in=N_IN_REF, n_out=N_OUT):
    """Every 5th of the 2022 days with data -> validation (all sequences), other 2022 days -> extra training. Returns (va, tr22)."""
    day = index["t"].dt.normalize().to_numpy(); days22 = np.unique(day[year == 2022]); vdays = set(days22[::5])
    isval = np.array([d in vdays for d in day]); st = sequence_starts(index, n_in, n_out)
    va = st[(year[st] == 2022) & isval[st]]
    tr22 = st[(year[st] == 2022) & ~isval[st] & ~isval[st + n_in + n_out - 1]]
    return va, tr22


# ----------------------------------------------------------------------------- features
def time_features(t):
    """t: pandas Timestamp (UTC) -> 4 floats: sin/cos local hour, sin/cos day of year."""
    tl = t + LOCAL_OFFSET; h = (tl.hour + tl.minute / 60.0) / 24.0; d = tl.dayofyear / 366.0
    return np.array([np.sin(2 * np.pi * h), np.cos(2 * np.pi * h), np.sin(2 * np.pi * d), np.cos(2 * np.pi * d)], np.float32)


def farneback(a, b):
    """Dense flow (2,H,W) in px per step such that a(x) ~ b(x + flow(x)).  a, b: dBZ fields."""
    import cv2
    ua = np.clip(a * (255.0 / DBZ_MAX), 0, 255).astype(np.uint8); ub = np.clip(b * (255.0 / DBZ_MAX), 0, 255).astype(np.uint8)
    f = cv2.calcOpticalFlowFarneback(ua, ub, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    return np.ascontiguousarray(f.transpose(2, 0, 1)).astype(np.float32)


def fill_flow(flow, echo, sigma=25.0):
    """Farneback is only meaningful where there is echo; elsewhere the field is ~0, which stalls the semi-Lagrangian
    trajectories. Fill: echo-weighted Gaussian smoothing of the flow (large sigma), falling back to the echo-weighted
    domain mean; blend with the local flow where echo is present."""
    import cv2
    w = np.clip(echo / 20.0, 0, 1).astype(np.float32); H, W = w.shape; r = 4; sg = sigma / r; ks = int(6 * sg) | 1
    small = lambda a: cv2.resize(a, (W // r, H // r), interpolation=cv2.INTER_AREA)
    up = lambda a: cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)
    ws = up(cv2.GaussianBlur(small(w), (ks, ks), sg)); fs = np.stack([up(cv2.GaussianBlur(small(flow[i] * w), (ks, ks), sg)) for i in range(2)])
    glob = (flow * w).sum((1, 2)) / (w.sum() + 1e-6)
    smooth = np.where(ws > 1e-3, fs / (ws + 1e-6), glob[:, None, None])
    return (w * flow + (1 - w) * smooth).astype(np.float32)


def flow_for(x):
    """x: (n_in, H, W) dBZ inputs -> mean flow over the last two frame pairs, filled outside the echoes."""
    f = 0.5 * (farneback(x[-2], x[-1]) + farneback(x[-3], x[-2]))
    return fill_flow(f, np.maximum(x[-1], x[-2]))


def _sample(img, px, py):
    """img (B,C,H,W), px/py (B,H,W) pixel coords -> bilinear samples, zeros outside."""
    H, W = img.shape[-2:]
    g = torch.stack([2 * px / (W - 1) - 1, 2 * py / (H - 1) - 1], -1)
    return F.grid_sample(img, g, mode="bilinear", padding_mode="zeros", align_corners=True)


def warp(last, disp):
    """Backward warp: out(x) = last(x - disp(x)).  last (B,1,H,W), disp (B,2,H,W) in px (dx, dy)."""
    B, _, H, W = last.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=last.device, dtype=last.dtype), torch.arange(W, device=last.device, dtype=last.dtype), indexing="ij")
    return _sample(last, xs[None] - disp[:, 0], ys[None] - disp[:, 1])


def advect(last, flow, n_lead=N_OUT, iters=2):
    """Semi-Lagrangian extrapolation of last (B,1,H,W) with constant flow (B,2,H,W) -> (B,n_lead,H,W)."""
    B, _, H, W = last.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=last.device, dtype=last.dtype), torch.arange(W, device=last.device, dtype=last.dtype), indexing="ij")
    outs = []
    for k in range(1, n_lead + 1):
        d = flow
        for _ in range(iters):  # evaluate the flow midway along the trajectory
            d = 0.5 * (flow + _sample(flow, xs[None] - 0.5 * k * d[:, 0], ys[None] - 0.5 * k * d[:, 1]))
        outs.append(_sample(last, xs[None] - k * d[:, 0], ys[None] - k * d[:, 1]))
    return torch.cat(outs, 1)


def build_inputs(frames_in, mask, cfg, flow=None, tfeat=None):
    """frames_in (B,4,H,W) dBZ, mask (1,1,H,W), flow (B,2,H,W) px, tfeat (B,4) -> x in normalised units (B,in_ch,H,W).
    Channel order: 4 inputs | mask | [12 advected, 2 flow/20] | [4 time]."""
    B, _, H, W = frames_in.shape
    x = [norm(frames_in, cfg.vmax), mask.expand(B, -1, -1, -1)]
    if cfg.adv:
        x.append(advect(norm(frames_in[:, -1:], cfg.vmax), flow)); x.append(flow / 20.0)
    if cfg.tod:
        x.append(tfeat[:, :, None, None].expand(B, 4, H, W))
    return torch.cat(x, 1)


# ----------------------------------------------------------------------------- model
class DualHeadUNet(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        self.cfg = cfg; ch = cfg.ch
        self.enc = nn.ModuleList(); c = cfg.in_ch
        for co in ch:
            self.enc.append(Block(c, co)); c = co
        self.dec = nn.ModuleList()
        for i in range(len(ch) - 1, 0, -1):
            self.dec.append(Block(ch[i] + ch[i - 1], ch[i - 1]))
        self.head = nn.Conv2d(ch[0], N_OUT, 1)
        if cfg.motion or cfg.residual:  # start as persistence / extrapolation
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.flow_head = nn.Conv2d(ch[0], 2 * N_OUT, 1) if cfg.motion else None
        if self.flow_head is not None:
            nn.init.zeros_(self.flow_head.weight); nn.init.zeros_(self.flow_head.bias)
        self.cls_head = nn.Conv2d(ch[0], cfg.n_cls * N_OUT, 1) if cfg.cls else None

    def forward(self, x, mask=None):
        """x: (B,in_ch,H,W) from build_inputs (mask already inside). Returns dict(reg=(B,12,H,W) normalised, cls=(B,3,12,H,W) logits|None)."""
        B, _, H, W = x.shape; ph, pw = pad16(H) - H, pad16(W) - W
        h = F.pad(x, (0, pw, 0, ph)); skips = []
        for i, blk in enumerate(self.enc):
            h = blk(h)
            if i < len(self.enc) - 1:
                skips.append(h); h = F.max_pool2d(h, 2)
        for blk in self.dec:
            h = F.interpolate(h, scale_factor=2, mode="nearest"); h = blk(torch.cat([h, skips.pop()], 1))
        h = h[..., :H, :W]; res = self.head(h); last = x[:, N_IN_REF - 1: N_IN_REF]
        if self.cfg.motion:
            flow = x[:, N_IN_REF + 1 + N_OUT: N_IN_REF + 3 + N_OUT].float() * 20.0
            delta = self.flow_head(h).float().view(B, N_OUT, 2, H, W) * 4.0
            k = torch.arange(1, N_OUT + 1, device=x.device, dtype=torch.float32)[None, :, None, None, None]
            disp = k * flow[:, None] + delta  # (B,12,2,H,W)
            base = torch.cat([warp(last.float(), disp[:, j]) for j in range(N_OUT)], 1)
            reg = base + res.float()
        elif self.cfg.residual:
            reg = last + res
        else:
            reg = res
        cls = self.cls_head(h).view(B, self.cfg.n_cls, N_OUT, H, W) if self.cls_head is not None else None
        return dict(reg=reg, cls=cls)


class DualHeadBackbone(nn.Module):
    """Any architecture of backbones.py with the same dual-head output: k = 1 + n_cls channels per lead (lead-major).
    Equal treatment: identical inputs (4 frames + mask), losses, schedule, augmentation, EMA and decoding as DualHeadUNet."""
    def __init__(self, cfg: Cfg):
        super().__init__(); from .backbones import build
        assert not (cfg.adv or cfg.tod or cfg.motion or cfg.residual), "DualHeadBackbone: plain inputs only"
        self.cfg = cfg; self.k = 1 + (cfg.n_cls if cfg.cls else 0); self.net = build(cfg.arch, N_IN_REF, N_OUT, k=self.k)

    def forward(self, x, mask=None):
        B, _, H, W = x.shape; y = self.net(x[:, :N_IN_REF], x[:, N_IN_REF:N_IN_REF + 1]).view(B, N_OUT, self.k, H, W)
        return dict(reg=y[:, :, 0], cls=(y[:, :, 1:].permute(0, 2, 1, 3, 4) if self.k > 1 else None))


def build_model(cfg: Cfg) -> nn.Module:
    return DualHeadUNet(cfg) if cfg.arch == "unet" else DualHeadBackbone(cfg)


# ----------------------------------------------------------------------------- losses
def ms_loss(pred, target, mask, scales=(4, 16)):
    tot = 0.0
    for s in scales:
        tot = tot + base_loss(F.avg_pool2d(pred * mask, s), F.avg_pool2d(target * mask, s), F.avg_pool2d(mask, s))
    return tot


def cls_loss(logits, target, mask, thr_norm=None):
    """logits (B,n_cls,12,H,W), target normalised (B,12,H,W). Masked BCE, averaged."""
    thr_norm = [t / DBZ_MAX for t in THR] if thr_norm is None else thr_norm
    y = torch.stack([(target >= t).float() for t in thr_norm], 1)
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    m = mask[:, None]
    return (bce * m).sum() / (m.expand_as(bce).sum() + 1e-6)


def total_loss(out, target, mask, kind: str, lam_cls=1000.0, lam_csi=100.0, cfg: Cfg | None = None):
    """kind: comma-separated subset of {ms, csi}; cls BCE added automatically when the model has the head."""
    p = out["reg"].float(); L = base_loss(p, target, mask)
    if "ms" in kind: L = L + ms_loss(p, target, mask)
    if "csi" in kind: L = L + lam_csi * soft_csi_loss(p, target, mask)
    if out["cls"] is not None: L = L + lam_cls * cls_loss(out["cls"].float(), target, mask, cfg.thr_norm if cfg is not None else None)
    return L


# ----------------------------------------------------------------------------- EMA
class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay; self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point: self.shadow[k].mul_(self.decay).add_(v.float(), alpha=1 - self.decay)
            else: self.shadow[k].copy_(v)

    def state_dict(self):
        return {k: v.clone() for k, v in self.shadow.items()}


# ----------------------------------------------------------------------------- inference helpers
FLOW_CH = N_IN_REF + 1 + N_OUT  # first of the two flow channels in build_inputs output (adv models)


def dihedral_inputs(x, k, flip, cfg):
    """dihedral() on the image channels, plus the matching rotation of the flow *vectors* (dx, dy) for adv models.
    torch.rot90(., 1, (2, 3)) maps (dx, dy) -> (dy, -dx); the flip of dim 3 maps dx -> -dx."""
    x = dihedral(x, k, flip)
    if cfg.adv:
        dx, dy = x[:, FLOW_CH], x[:, FLOW_CH + 1]
        for _ in range(k % 4): dx, dy = dy, -dx
        if flip: dx = -dx
        x = torch.cat([x[:, :FLOW_CH], dx[:, None], dy[:, None], x[:, FLOW_CH + 2:]], 1)
    return x


def predict_fields(model, x, tta=False, cfg=None):
    """-> (reg (B,12,H,W) normalised, prob (B,3,12,H,W) or None), optionally averaged over the 8 dihedral transforms."""
    if not tta:
        o = model(x); return o["reg"].float(), (torch.sigmoid(o["cls"].float()) if o["cls"] is not None else None)
    cfg = cfg if cfg is not None else Cfg(); regs, probs = [], []
    for k in range(4):
        for fl in (False, True):
            o = model(dihedral_inputs(x, k, fl, cfg)); r = o["reg"].float()
            r = torch.rot90(r.flip(3) if fl else r, -k, (2, 3)); regs.append(r)
            if o["cls"] is not None:
                c = torch.sigmoid(o["cls"].float()); c = c.flip(4) if fl else c; probs.append(torch.rot90(c, -k, (3, 4)))
    return torch.stack(regs).mean(0), (torch.stack(probs).mean(0) if probs else None)


PGRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


class PStarAcc:
    """Hits/misses/false alarms for every candidate probability threshold, per lead and dBZ threshold."""
    def __init__(self, dev, thr=THR):
        self.thr = list(thr)
        self.c = torch.zeros(len(self.thr), N_OUT, len(PGRID), 3, dtype=torch.float64, device=dev); self.pg = torch.tensor(PGRID, device=dev, dtype=torch.float32)

    def update(self, prob, y_dbz, mask):
        m = mask.bool()
        for j, t in enumerate(self.thr):
            ob = (y_dbz >= t) & m
            for i, p in enumerate(self.pg):
                pb = (prob[:, j] >= p) & m
                self.c[j, :, i, 0] += (pb & ob).sum((0, 2, 3)); self.c[j, :, i, 1] += (~pb & ob).sum((0, 2, 3)); self.c[j, :, i, 2] += (pb & ~ob).sum((0, 2, 3))

    def best(self):
        c = self.c.cpu().numpy(); csi = c[..., 0] / np.maximum(c.sum(-1), 1)
        return PGRID[csi.argmax(-1)], csi.max(-1)  # (3,12) p*, (3,12) val CSI


def compose(reg_dbz, prob, pstar, thr=THR):
    """Composite field: exceedance decided by the classifiers (p >= p*), amplitude inside each band from the regression.
    reg_dbz (B,12,H,W) field units; prob (B,n_cls,12,H,W); pstar (n_cls,12) -> (B,12,H,W)."""
    n = len(thr); ps = torch.as_tensor(pstar, device=prob.device, dtype=prob.dtype)[None, :, :, None, None]
    ex = prob >= ps; lvl = torch.amax(ex.int() * torch.arange(1, n + 1, device=prob.device)[None, :, None, None, None], 1)  # highest exceeded band
    lo = torch.tensor([0.0, *thr], device=reg_dbz.device)[lvl]; hi = torch.tensor([*(t - 0.1 for t in thr), 1e3], device=reg_dbz.device)[lvl]
    return torch.minimum(torch.maximum(reg_dbz, lo), hi)
