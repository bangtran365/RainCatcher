#!/usr/bin/env python
"""Write raincatcher/exprecast.py, the exPreCast baseline, from the official exPreCast code.

exPreCast (Song, Chang and Hong, ICLR 2026, "Extreme Weather Nowcasting via Local Precipitation Pattern Prediction") is one
of the network baselines of the paper. Its official repository, https://github.com/tony890048/exPreCast, has no license
file, so its code is not redistributed here. This script takes model.py of that repository, at the commit that the paper
used, and writes raincatcher/exprecast.py, which git ignores. Run it once before training or scoring an exPreCast model;
nothing else in this repository needs it.

What it does to model.py, and nothing else:
  - timm's DropPath and trunc_normal_ are replaced by local equivalents, so that timm is not required;
  - three debugging print statements in the forward pass are removed;
  - the loss of the authors' training recipe (FACL: Yan et al., NeurIPS 2024) and the wrapper ExPreCastNet, which gives the
    model the interface of raincatcher/backbones.py, are appended. Both were written for this project.
Apart from comments (the header, which names the source, and the description of the loss schedule), the result is the file
that produced the exPreCast rows of the paper.

usage: python scripts/get_exprecast.py                                     # downloads model.py from GitHub
       python scripts/get_exprecast.py --src /path/to/exPreCast/model.py   # uses a copy that you already have
       add --force to accept a model.py whose checksum differs (a later commit); the patches must still apply
"""
import argparse, hashlib, pathlib, sys, urllib.request

COMMIT = "092922c126bdf6098fbda2e08b2f1f3b2873bd9a"       # 9 February 2026, the state used for the paper
URL = f"https://raw.githubusercontent.com/tony890048/exPreCast/{COMMIT}/model.py"
SHA256 = "1d8fa4d16ea9631dd8b3addfeaaa3ca36d0f641f9dfc307588b7ee9424e70625"       # of model.py at that commit
OUT = pathlib.Path(__file__).resolve().parents[1] / "raincatcher" / "exprecast.py"

HEADER = f'''"""exPreCast (Song, Chang and Hong, ICLR 2026, "Extreme Weather Nowcasting via Local Precipitation Pattern Prediction").
Written by scripts/get_exprecast.py from model.py of https://github.com/tony890048/exPreCast (commit {COMMIT[:7]}). That
repository has no license file, so this file is not redistributed: git ignores it. It is used as a baseline for comparison.
Changes: timm's DropPath / trunc_normal_ replaced by local equivalents, debugging prints removed, plus (at the end of this file)
the FACL loss and the `ExPreCastNet` wrapper that gives the model the interface of backbones.py (frames + mask in, lead-major channels out).
Native recipe (their train.py): AdamW lr 1e-3 wd 0, 20 % linear warm-up then cosine to 1e-3 x lr, batch 16, FACL loss
(linear blend from the correlation term to the amplitude term over the first 60 % of the steps, then amplitude only),
no augmentation, no EMA, fp32, model.init_weights()."""
from __future__ import annotations
'''

TIMM = "from timm.layers import DropPath, trunc_normal_\n"
ANCHOR = "from einops import rearrange\n\n"
PRINTS = ("        print('After 1 CDU:', x.shape)\n",
          "            print(f'SwinBlock {i+1} input shape: {x.shape}')\n",
          "        print(f'After PatchExpanding3D: {x.shape}')\n")

# local equivalents of the two timm functions (inserted after the imports)
LOCAL = r'''
def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    return nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)


class DropPath(nn.Module):
    """Stochastic depth per sample (same semantics as timm.layers.DropPath)."""
    def __init__(self, drop_prob=0.):
        super().__init__(); self.drop_prob = drop_prob
    def forward(self, x):
        if self.drop_prob == 0. or not self.training: return x
        keep = 1 - self.drop_prob
        m = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * m / keep


'''

# appended to model.py: the loss of the authors' recipe and the wrapper for raincatcher/backbones.py
TAIL = r'''

# ----------------------------------------------------------------------------- native loss (loss.py of the repository)
class FACL(nn.Module):
    """Fourier Amplitude and Correlation Loss with the schedule of loss.py of the exPreCast repository. prob, the weight of
    the amplitude term, rises linearly from 0 to 1 over the first (1 - const_ratio) of the steps and then stays at 1:
    loss = prob * MSE(|F(pred)|, |F(gt)|) + (1 - prob) * (1 - corr(F(pred), F(gt))), scaled by sqrt(H W).
    `step` is advanced once per call (per micro-batch), so total_step = number of micro-batches in the run."""
    def __init__(self, total_step, const_ratio=0.4, prob_init=1, prob_end=0):
        super().__init__()
        const_step = int(total_step * const_ratio)
        self.prob_thres = torch.linspace(prob_init, prob_end, max(int(total_step - const_step), 1)); self.step = 0

    def get_thres(self):
        prob = self.prob_thres[self.step] if self.step < len(self.prob_thres) else self.prob_thres[-1]
        self.step += 1
        return 1 - prob

    @staticmethod
    def fal(fp, fg): return nn.MSELoss()(fp.abs(), fg.abs())

    @staticmethod
    def fcl(fp, fg):
        num = (torch.conj(fp) * fg).sum().real
        den = torch.sqrt((fg.abs() ** 2).sum() * (fp.abs() ** 2).sum())
        return 1. - num / den

    def forward(self, pred, gt):
        fp = torch.fft.fftn(pred.float(), dim=[-1, -2], norm="ortho"); fg = torch.fft.fftn(gt.float(), dim=[-1, -2], norm="ortho")
        prob = self.get_thres(); H, W = pred.shape[-2:]
        return (prob * self.fal(fp, fg) + (1 - prob) * self.fcl(fp, fg)) * float(np.sqrt(H * W))


# ----------------------------------------------------------------------------- wrapper for raincatcher/backbones.py
class ExPreCastNet(nn.Module):
    """Interface of raincatcher/backbones.py: x (B, n_in, H, W) normalised field + mask (1|B, 1, H, W) -> (B, n_out * k, H, W), lead-major.
    The published configuration (embed 96, depths [2, 6, 2, 2], heads [3, 6, 12, 24], window (2, 7, 7), patch (2, 4, 4)) with
    input_frames = n_in and output_frames = n_out; k output channels per lead come out of the patch-expanding head (out_chans = k).
    The mask is not fed to the network (the published model takes the radar frames only); H and W are padded to a multiple of 32
    (patch 4 x three 2x merges) and cropped back."""
    def __init__(self, n_in=4, n_out=12, k=1):
        super().__init__()
        self.n_in, self.n_out, self.k = n_in, n_out, k
        self.net = exPreCast(input_frames=n_in, output_frames=n_out, in_chans=1, out_chans=k, depths=[2, 6, 2, 2])
        self.net.init_weights()

    def forward(self, x, mask=None):
        B, T, H, W = x.shape; P = 32
        Hp, Wp = -(-H // P) * P, -(-W // P) * P
        x = F.pad(x, (0, Wp - W, 0, Hp - H))[:, None]                  # (B, 1, T, Hp, Wp)
        y = self.net(x)                                                 # (B, k, n_out, Hp, Wp)
        y = y.permute(0, 2, 1, 3, 4).reshape(B, self.n_out * self.k, Hp, Wp)
        return y[..., :H, :W]
'''


def once(text, old, new):
    if text.count(old) != 1:
        sys.exit(f"model.py does not look as expected: {old.strip()!r} occurs {text.count(old)} times instead of once. Nothing was written.")
    return text.replace(old, new)


def main():
    ap = argparse.ArgumentParser(description="Write raincatcher/exprecast.py from the official exPreCast model.py.")
    ap.add_argument("--src", default=None, help="path of a local copy of model.py; default: download it from GitHub")
    ap.add_argument("--force", action="store_true", help="accept a model.py whose checksum is not the expected one")
    A = ap.parse_args()
    if A.src:
        raw = pathlib.Path(A.src).read_bytes(); where = A.src
    else:
        print(f"downloading {URL}"); where = URL
        with urllib.request.urlopen(URL, timeout=60) as r: raw = r.read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA256:
        msg = f"{where}: SHA-256 is {digest}, expected {SHA256} (model.py at commit {COMMIT[:7]})."
        if not A.force: sys.exit(msg + " Nothing was written; add --force to patch this file anyway.")
        print("warning: " + msg)
    src = raw.decode("utf-8")
    src = once(src, TIMM, "")
    src = once(src, ANCHOR, ANCHOR + LOCAL)
    for p in PRINTS: src = once(src, p, "")
    text = HEADER + src + TAIL
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({len(text.splitlines())} lines). Git ignores this file: do not add it to a public repository.")


if __name__ == "__main__":
    main()
