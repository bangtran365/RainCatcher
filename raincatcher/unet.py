"""UNet nowcaster: N_IN dBZ frames in -> N_OUT dBZ frames out (direct multi-lead regression)."""
from __future__ import annotations
import torch, torch.nn as nn, torch.nn.functional as F

DBZ_MAX = 65.0
PAD = 336  # 330 -> 336 (divisible by 16); other grids: pad16()


def pad16(n):
    return -(-n // 16) * 16


def norm(x, vmax=DBZ_MAX):   # dBZ -> [0,1]
    return (x / vmax).clamp(0, 1)


def denorm(y, vmax=DBZ_MAX):
    return y.clamp(0, 1) * vmax


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
            nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU())
    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, n_in=4, n_out=12, ch=(64, 128, 256, 512, 512), k=1):
        super().__init__()
        n_out = n_out * k
        self.enc = nn.ModuleList()
        c = n_in + 1  # + mask channel
        for co in ch:
            self.enc.append(Block(c, co)); c = co
        self.dec = nn.ModuleList()
        for i in range(len(ch) - 1, 0, -1):
            self.dec.append(Block(ch[i] + ch[i - 1], ch[i - 1]))
        self.head = nn.Conv2d(ch[0], n_out, 1)

    def forward(self, x, mask):
        """x: (B, n_in, H, W) in [0,1]; mask: (1,1,H,W). Returns (B, n_out, H, W) in [0,1]-ish."""
        B, _, H, W = x.shape
        ph, pw = pad16(H) - H, pad16(W) - W
        x = F.pad(torch.cat([x, mask.expand(B, -1, -1, -1)], 1), (0, pw, 0, ph))
        skips = []
        for i, blk in enumerate(self.enc):
            x = blk(x)
            if i < len(self.enc) - 1:
                skips.append(x); x = F.max_pool2d(x, 2)
        for blk in self.dec:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = blk(torch.cat([x, skips.pop()], 1))
        y = self.head(x)[..., :H, :W]
        return y
