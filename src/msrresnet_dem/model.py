"""Generator MSRResNet dan Discriminator VGG-128 untuk DEM satu kanal.

Generator diadaptasi dari baseline MSRResNet AIM 2019 (Zhang et al., 2019; dirujuk
Jiang et al., 2023) dengan perubahan:
  * in/out 1 kanal (elevasi ternormalisasi 0-255, float)
  * mendukung skala 8x (3 blok upsampling) dan 4x (2 blok)  [pedoman 4.2]
  * aktivasi dapat dipilih (Fig. 3b paper: ReLU)
  * mode interpolasi global skip dapat dipilih
Output TIDAK di-clamp (pedoman: tanpa clipping).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init


def _init_weights(modules, scale: float = 1.0):
    for m in modules:
        for sub in m.modules():
            if isinstance(sub, (nn.Conv2d, nn.Linear)):
                init.kaiming_normal_(sub.weight, a=0, mode="fan_in")
                sub.weight.data *= scale
                if sub.bias is not None:
                    sub.bias.data.zero_()
            elif isinstance(sub, nn.BatchNorm2d):
                init.constant_(sub.weight, 1)
                init.constant_(sub.bias, 0)


def _act(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "lrelu":
        return nn.LeakyReLU(0.1, inplace=True)
    raise ValueError(f"aktivasi tidak dikenal: {name}")


class ResidualBlockNoBN(nn.Module):
    """Conv3x3 - ReLU - Conv3x3 + identity (tanpa BN)."""

    def __init__(self, nf: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf, nf, 3, 1, 1)
        _init_weights([self.conv1, self.conv2], 0.1)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(x)))


class MSRResNet(nn.Module):
    def __init__(self, in_nc=1, out_nc=1, nf=64, nb=16, upscale=8,
                 act="relu", skip_mode="bilinear"):
        super().__init__()
        n_up = int(round(math.log2(upscale)))
        if 2 ** n_up != upscale or n_up < 1:
            raise ValueError("upscale harus pangkat 2 (4 atau 8 untuk proyek ini)")
        self.upscale = upscale
        self.skip_mode = skip_mode

        self.conv_first = nn.Conv2d(in_nc, nf, 3, 1, 1)
        self.act_first = _act(act)
        self.trunk = nn.Sequential(*[ResidualBlockNoBN(nf) for _ in range(nb)])

        ups = []
        for _ in range(n_up):
            ups += [nn.Conv2d(nf, nf * 4, 3, 1, 1), nn.PixelShuffle(2), _act(act)]
        self.upsampler = nn.Sequential(*ups)

        self.hr_conv = nn.Conv2d(nf, nf, 3, 1, 1)
        self.act_hr = _act(act)
        self.conv_last = nn.Conv2d(nf, out_nc, 3, 1, 1)
        _init_weights([self.conv_first, self.upsampler, self.hr_conv, self.conv_last], 0.1)

    def global_skip(self, x):
        kw = {} if self.skip_mode == "nearest" else {"align_corners": False}
        return F.interpolate(x, scale_factor=self.upscale, mode=self.skip_mode, **kw)

    def forward(self, x):
        fea = self.act_first(self.conv_first(x))
        out = self.trunk(fea)
        out = self.upsampler(out)
        out = self.conv_last(self.act_hr(self.hr_conv(out)))
        return out + self.global_skip(x)  # global skip connection (Fig. 3b, Element-Wise-Sum)


class DiscriminatorVGG128(nn.Module):
    """Conv-[Conv-BN-LeakyReLU]xN - Linear-LeakyReLU-Linear (Fig. 3c paper).

    Struktur mengikuti Discriminator_VGG_128 (ESRGAN/SRGAN). Input 1x128x128.
    Output: logit (tanpa sigmoid; sigmoid ada di BCEWithLogits).
    """

    def __init__(self, in_nc=1, nf=64, in_size=128):
        super().__init__()
        if in_size % 32:
            raise ValueError("in_size harus kelipatan 32")
        lrelu = lambda: nn.LeakyReLU(0.2, inplace=True)  # noqa: E731

        def block(cin, cout, k, s):
            return [nn.Conv2d(cin, cout, k, s, (k - 1) // 2 if k == 3 else 1, bias=False),
                    nn.BatchNorm2d(cout), lrelu()]

        layers = [nn.Conv2d(in_nc, nf, 3, 1, 1), lrelu()]
        layers += block(nf, nf, 4, 2)
        chans = [(nf, nf * 2), (nf * 2, nf * 4), (nf * 4, nf * 8), (nf * 8, nf * 8)]
        for cin, cout in chans:
            layers += block(cin, cout, 3, 1)
            layers += block(cout, cout, 4, 2)
        self.features = nn.Sequential(*layers)
        side = in_size // 32
        self.classifier = nn.Sequential(nn.Linear(nf * 8 * side * side, 100), lrelu(), nn.Linear(100, 1))
        _init_weights([self], 1.0)

    def forward(self, x):
        return self.classifier(torch.flatten(self.features(x), 1))


def build_generator(mcfg: dict, scale: int) -> MSRResNet:
    """mcfg = bagian `model:` dari configs/train.yaml. 1 kanal masuk/keluar [SEPAKAT]."""
    return MSRResNet(1, 1, int(mcfg["nf"]), int(mcfg["nb"]), int(scale), mcfg["act"], mcfg["skip_mode"])


def build_discriminator(mcfg: dict, hr_size: int = 128) -> DiscriminatorVGG128:
    return DiscriminatorVGG128(1, int(mcfg["d_nf"]), hr_size)