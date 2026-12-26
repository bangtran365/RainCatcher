"""The network architectures of the comparison (the backbones). Every model: input (B, N_IN, H, W) normalised dBZ in [0,1] + mask (1,1,H,W),
output (B, N_OUT, H, W). All predict the 12 leads in one shot (no autoregression), so the loss/schedule is identical.

unet       ours (unet.py): 5-level UNet, GroupNorm+SiLU, 19.6 M
rainnet    Ayzel et al. 2020 (GMD): plain 5-level UNet 64..1024, ReLU, dropout at the two deepest levels (one-shot 12-out here)
smaat_unet Trebing et al. 2021: UNet with depthwise-separable convs + CBAM attention on the skips
convlstm   Shi et al. 2015: encoder-forecaster ConvLSTM at 1/4 resolution (2 layers, 96 hidden)
predrnn    Wang et al. 2017: ST-LSTM stack at 1/4 resolution (4 layers, 64 hidden), one-shot via feeding zeros for future steps
simvp      Gao et al. 2022 (SimVP v1): conv encoder -> Inception-UNet translator -> conv decoder
exprecast  Song et al. 2026 (ICLR): 3-D Swin encoder-decoder with cubic dual upsampling, 32 M. Its code is not part of this
           repository (the official repository has no license): scripts/get_exprecast.py writes raincatcher/exprecast.py
"""
from __future__ import annotations
import torch, torch.nn as nn, torch.nn.functional as F
from .unet import UNet, pad16

__all__ = ["build", "UNet"]


def _pad(x, H, W):
    return F.pad(x, (0, pad16(W) - W, 0, pad16(H) - H))


# ----------------------------------------------------------------------------- RainNet
class _RNBlock(nn.Module):
    def __init__(self, cin, cout, drop=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
                                 nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True),
                                 nn.Dropout2d(drop) if drop else nn.Identity())
    def forward(self, x): return self.net(x)


class RainNet(nn.Module):
    def __init__(self, n_in=4, n_out=12, ch=(64, 128, 256, 512, 1024), k=1):
        super().__init__()
        n_out = n_out * k
        self.enc = nn.ModuleList(); c = n_in + 1
        for i, co in enumerate(ch):
            self.enc.append(_RNBlock(c, co, drop=0.5 if i >= len(ch) - 2 else 0.0)); c = co
        self.dec = nn.ModuleList([_RNBlock(ch[i] + ch[i - 1], ch[i - 1]) for i in range(len(ch) - 1, 0, -1)])
        self.head = nn.Conv2d(ch[0], n_out, 1)  # paper: 3x3 conv->2 ch->ReLU->1 out; that bottleneck dies with 12 outputs
    def forward(self, x, mask):
        B, _, H, W = x.shape; x = _pad(torch.cat([x, mask.expand(B, -1, -1, -1)], 1), H, W); skips = []
        for i, b in enumerate(self.enc):
            x = b(x)
            if i < len(self.enc) - 1: skips.append(x); x = F.max_pool2d(x, 2)
        for b in self.dec:
            x = b(torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), skips.pop()], 1))
        return self.head(x)[..., :H, :W]


# ----------------------------------------------------------------------------- SmaAt-UNet
class _DSConv(nn.Module):
    def __init__(self, cin, cout, k=2):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cin * k, 3, padding=1, groups=cin), nn.Conv2d(cin * k, cout, 1),
                                 nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                 nn.Conv2d(cout, cout * k, 3, padding=1, groups=cout), nn.Conv2d(cout * k, cout, 1),
                                 nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
    def forward(self, x): return self.net(x)


class _CBAM(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(inplace=True), nn.Linear(c // r, c))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3)
    def forward(self, x):
        b, c = x.shape[:2]
        ca = torch.sigmoid(self.mlp(x.mean((2, 3))) + self.mlp(x.amax((2, 3)))).view(b, c, 1, 1); x = x * ca
        sa = torch.sigmoid(self.spatial(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))
        return x * sa


class SmaAtUNet(nn.Module):
    def __init__(self, n_in=4, n_out=12, ch=(64, 128, 256, 512, 1024), k=1):
        super().__init__()
        n_out = n_out * k
        self.enc = nn.ModuleList(); self.att = nn.ModuleList(); c = n_in + 1
        for co in ch:
            self.enc.append(_DSConv(c, co)); self.att.append(_CBAM(co)); c = co
        self.dec = nn.ModuleList([_DSConv(ch[i] + ch[i - 1], ch[i - 1]) for i in range(len(ch) - 1, 0, -1)])
        self.head = nn.Conv2d(ch[0], n_out, 1)
    def forward(self, x, mask):
        B, _, H, W = x.shape; x = _pad(torch.cat([x, mask.expand(B, -1, -1, -1)], 1), H, W); skips = []
        for i, (b, a) in enumerate(zip(self.enc, self.att)):
            x = b(x)
            if i < len(self.enc) - 1: skips.append(a(x)); x = F.max_pool2d(x, 2)
            else: x = a(x)
        for b in self.dec:
            x = b(torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), skips.pop()], 1))
        return self.head(x)[..., :H, :W]


# ----------------------------------------------------------------------------- shared patch encoder/decoder (stride 4)
class _Enc4(nn.Module):
    def __init__(self, cin, c):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, c // 2, 3, stride=2, padding=1), nn.GroupNorm(8, c // 2), nn.SiLU(),
                                 nn.Conv2d(c // 2, c, 3, stride=2, padding=1), nn.GroupNorm(8, c), nn.SiLU())
    def forward(self, x): return self.net(x)


class _Dec4(nn.Module):
    def __init__(self, c, cout):
        super().__init__()
        self.net = nn.Sequential(nn.ConvTranspose2d(c, c // 2, 4, stride=2, padding=1), nn.GroupNorm(8, c // 2), nn.SiLU(),
                                 nn.ConvTranspose2d(c // 2, c // 4, 4, stride=2, padding=1), nn.GroupNorm(8, c // 4), nn.SiLU(),
                                 nn.Conv2d(c // 4, cout, 3, padding=1))
    def forward(self, x): return self.net(x)


# ----------------------------------------------------------------------------- ConvLSTM
class ConvLSTMCell(nn.Module):
    def __init__(self, cin, ch, k=5):
        super().__init__()
        self.conv = nn.Conv2d(cin + ch, 4 * ch, k, padding=k // 2); self.ch = ch; self.norm = nn.GroupNorm(8, 4 * ch)
    def forward(self, x, state):
        h, c = state
        i, f, o, g = self.norm(self.conv(torch.cat([x, h], 1))).chunk(4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g); h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class ConvLSTMNet(nn.Module):
    """Encoder-forecaster: 2 ConvLSTM layers encode the N_IN frames; the forecaster (same cells, continued state,
    zero input) rolls N_OUT steps; each hidden state is decoded to a frame."""
    def __init__(self, n_in=4, n_out=12, c=64, layers=2, k=1):
        super().__init__()
        self.n_out = n_out; self.enc = _Enc4(2, c)
        self.cells = nn.ModuleList([ConvLSTMCell(c, c) for _ in range(layers)]); self.dec = _Dec4(c, k)
    def forward(self, x, mask):
        B, T, H, W = x.shape; m = mask.expand(B, -1, -1, -1)
        feats = [self.enc(_pad(torch.cat([x[:, t:t + 1], m], 1), H, W)) for t in range(T)]
        h0 = feats[0]; states = [(torch.zeros_like(h0), torch.zeros_like(h0)) for _ in self.cells]
        for t in range(T):
            inp = feats[t]
            for l, cell in enumerate(self.cells):
                states[l] = cell(inp, states[l]); inp = states[l][0]
        outs = []; zero = torch.zeros_like(h0)
        for _ in range(self.n_out):
            inp = zero
            for l, cell in enumerate(self.cells):
                states[l] = cell(inp, states[l]); inp = states[l][0]
            outs.append(self.dec(inp)[..., :H, :W])
        return torch.cat(outs, 1)


# ----------------------------------------------------------------------------- PredRNN (ST-LSTM)
class STLSTMCell(nn.Module):
    def __init__(self, cin, ch, k=5):
        super().__init__()
        self.ch = ch
        self.conv_x = nn.Sequential(nn.Conv2d(cin, 7 * ch, k, padding=k // 2), nn.GroupNorm(7, 7 * ch))
        self.conv_h = nn.Sequential(nn.Conv2d(ch, 4 * ch, k, padding=k // 2), nn.GroupNorm(4, 4 * ch))
        self.conv_m = nn.Sequential(nn.Conv2d(ch, 3 * ch, k, padding=k // 2), nn.GroupNorm(3, 3 * ch))
        self.conv_o = nn.Sequential(nn.Conv2d(2 * ch, ch, k, padding=k // 2), nn.GroupNorm(1, ch))
        self.conv_last = nn.Conv2d(2 * ch, ch, 1)
    def forward(self, x, h, c, m):
        i_x, f_x, g_x, i_xp, f_xp, g_xp, o_x = self.conv_x(x).chunk(7, 1)
        i_h, f_h, g_h, o_h = self.conv_h(h).chunk(4, 1)
        i_m, f_m, g_m = self.conv_m(m).chunk(3, 1)
        c = torch.sigmoid(f_x + f_h) * c + torch.sigmoid(i_x + i_h) * torch.tanh(g_x + g_h)
        m = torch.sigmoid(f_xp + f_m) * m + torch.sigmoid(i_xp + i_m) * torch.tanh(g_xp + g_m)
        o = torch.sigmoid(o_x + o_h + self.conv_o(torch.cat([c, m], 1)))
        h = o * torch.tanh(self.conv_last(torch.cat([c, m], 1)))
        return h, c, m


class PredRNN(nn.Module):
    def __init__(self, n_in=4, n_out=12, c=64, layers=4, k=1):
        super().__init__()
        self.n_in, self.n_out = n_in, n_out; self.enc = _Enc4(2, c)
        self.cells = nn.ModuleList([STLSTMCell(c, c, k=3) for _ in range(layers)]); self.dec = _Dec4(c, k)
    def forward(self, x, mask):
        B, T, H, W = x.shape; m = mask.expand(B, -1, -1, -1)
        feats = [self.enc(_pad(torch.cat([x[:, t:t + 1], m], 1), H, W)) for t in range(T)]
        z = torch.zeros_like(feats[0]); hs = [z.clone() for _ in self.cells]; cs = [z.clone() for _ in self.cells]; mem = z.clone()
        outs = []
        for t in range(T + self.n_out):
            inp = feats[t] if t < T else z
            for l, cell in enumerate(self.cells):
                hs[l], cs[l], mem = cell(inp, hs[l], cs[l], mem); inp = hs[l]
            if t >= T: outs.append(self.dec(hs[-1])[..., :H, :W])
        return torch.cat(outs, 1)


# ----------------------------------------------------------------------------- SimVP
class _Incep(nn.Module):
    def __init__(self, cin, cout, ks=(3, 5, 7, 11)):
        super().__init__()
        self.pre = nn.Conv2d(cin, cout, 1)
        self.branches = nn.ModuleList([nn.Sequential(nn.Conv2d(cout, cout, k, padding=k // 2, groups=8), nn.GroupNorm(8, cout), nn.SiLU()) for k in ks])
    def forward(self, x):
        x = self.pre(x); return sum(b(x) for b in self.branches)


class SimVP(nn.Module):
    """Encoder (stride 4) on each frame -> stack time into channels -> Inception-UNet translator -> decoder."""
    def __init__(self, n_in=4, n_out=12, c=64, hid=256, depth=4, k=1):
        super().__init__()
        self.n_in, self.n_out = n_in, n_out; self.enc = _Enc4(2, c)
        self.down = nn.ModuleList([_Incep(n_in * c if i == 0 else hid, hid) for i in range(depth)])
        self.up = nn.ModuleList([_Incep(hid if i == 0 else 2 * hid, hid) for i in range(depth)])
        self.out = nn.Conv2d(hid, n_out * c, 1); self.dec = _Dec4(c, k); self.c = c
    def forward(self, x, mask):
        B, T, H, W = x.shape; m = mask.expand(B, -1, -1, -1)
        z = torch.stack([self.enc(_pad(torch.cat([x[:, t:t + 1], m], 1), H, W)) for t in range(T)], 1)
        z = z.flatten(1, 2); skips = []
        for i, b in enumerate(self.down):
            z = b(z); skips.append(z)
        skips.pop()
        for i, b in enumerate(self.up):
            z = b(z) if i == 0 else b(torch.cat([z, skips.pop()], 1))
        z = self.out(z).view(B, self.n_out, self.c, z.shape[-2], z.shape[-1])
        return torch.cat([self.dec(z[:, t])[..., :H, :W] for t in range(self.n_out)], 1)


def build(name: str, n_in=4, n_out=12, k=1) -> nn.Module:
    """k = output channels per lead (1: regression only; 1 + n_cls for the dual-head variants), ordered lead-major."""
    if name == "exprecast":
        try:
            from .exprecast import ExPreCastNet
        except ModuleNotFoundError as e:
            if e.name != f"{__package__}.exprecast": raise      # another missing package (e.g., einops)
            raise ModuleNotFoundError("raincatcher/exprecast.py is not part of this repository, because the official exPreCast code "
                                      "has no license. Create it with:  python scripts/get_exprecast.py", name=e.name) from e
        return ExPreCastNet(n_in, n_out, k=k)
    return {"unet": UNet, "rainnet": RainNet, "smaat_unet": SmaAtUNet, "convlstm": ConvLSTMNet,
            "predrnn": PredRNN, "simvp": SimVP}[name](n_in, n_out, k=k)
