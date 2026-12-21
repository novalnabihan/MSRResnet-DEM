"""Lima komponen loss generator (Jiang et al., 2023, rumus 1):

    L = alpha L_GAN + beta L_elev + gamma L_slope + theta L_curv + delta L_perc

Satuan tiap komponen [SEPAKAT 3 Des, pedoman 4.2]:
* L_elev  : MSE elevasi dalam METER (m^2), setelah denormalisasi.
* L_slope : MSE slope dalam DERAJAT (deg^2), dari elevasi meter, jendela 3x3 penuh.
* L_curv  : MSE C_total = k_n * k_t (1/m^2, dikali curv_scale), dari elevasi meter.
* L_perc  : MSE fitur VGG19 pralatih beku; input Z_norm/255 (0-1), diulang 3 kanal,
            TANPA normalisasi mean/std ImageNet.
* L_GAN   : vanilla (BCE), discriminator menerima skala ternormalisasi 0-255.
Tanpa mask di loss [SEPAKAT]: laut (0 m) ikut dihitung.
Denormalisasi dilakukan di dalam graf, jadi gradien tetap mengalir ke generator.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import terrain
from .normalization import NormStats

TERMS = ("gan", "elev", "slope", "curv", "perc")
WEIGHT_KEY = {"gan": "alpha_gan", "elev": "beta_elev", "slope": "gamma_slope",
              "curv": "theta_curv", "perc": "delta_perc"}


class VGGFeature(nn.Module):
    """VGG19.features[:layer+1], beku. Input 1 kanal 0-255 -> /255 -> 3 kanal (tanpa normalisasi ImageNet)."""

    def __init__(self, layer: int = 34, pretrained: bool = True):
        super().__init__()
        from torchvision.models import VGG19_Weights, vgg19
        net = vgg19(weights=VGG19_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = nn.Sequential(*list(net.features.children())[: layer + 1]).eval()
        for p in self.features.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True):   # VGG selalu mode eval
        super().train(mode)
        self.features.eval()
        return self

    def forward(self, x_norm255):
        return self.features((x_norm255 / 255.0).repeat(1, 3, 1, 1))


class GANLoss(nn.Module):
    """GAN vanilla (SRGAN): G meminimalkan -log D(G(x)); D = BCE real vs fake. Input logit."""

    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def generator(self, d_fake):
        return self.bce(d_fake, torch.ones_like(d_fake))

    def discriminator(self, d_real, d_fake):
        return self.bce(d_real, torch.ones_like(d_real)) + self.bce(d_fake, torch.zeros_like(d_fake))


class GeneratorLoss(nn.Module):
    """lcfg = bagian `loss:` dari configs/train.yaml."""

    def __init__(self, lcfg: dict, stats: NormStats, hx: float, hy: float, vgg_pretrained: bool = True):
        super().__init__()
        self.cfg = {k: float(v) for k, v in lcfg.items()}
        self.stats = stats
        self.hx, self.hy = float(hx), float(hy)
        self.w = {t: self.cfg[WEIGHT_KEY[t]] for t in TERMS}
        self.gan = GANLoss()
        self.vgg = VGGFeature(int(self.cfg["vgg_layer"]), vgg_pretrained) if self.w["perc"] > 0 else None

    def terms(self, sr, hr, d_fake=None) -> dict:
        """sr, hr: (B,1,H,W) skala 0-255. Mengembalikan dict komponen loss SEBELUM dibobot."""
        c = self.cfg
        z_sr, z_hr = self.stats.denormalize(sr), self.stats.denormalize(hr)   # meter
        out = {"elev": F.mse_loss(z_sr, z_hr)}
        if self.w["slope"] > 0:
            out["slope"] = F.mse_loss(terrain.slope_deg(z_sr, self.hx, self.hy, c["slope_eps"]),
                                      terrain.slope_deg(z_hr, self.hx, self.hy, c["slope_eps"]))
        if self.w["curv"] > 0:
            k = c["curv_scale"]
            out["curv"] = F.mse_loss(terrain.total_curvature(z_sr, self.hx, self.hy, c["curv_eps"]) * k,
                                     terrain.total_curvature(z_hr, self.hx, self.hy, c["curv_eps"]) * k)
        if self.vgg is not None:
            with torch.no_grad():
                f_hr = self.vgg(hr)
            out["perc"] = F.mse_loss(self.vgg(sr), f_hr)
        if d_fake is not None and self.w["gan"] > 0:
            out["gan"] = self.gan.generator(d_fake)
        return out

    def forward(self, sr, hr, d_fake=None):
        t = self.terms(sr, hr, d_fake)
        total = sum(self.w[k] * v for k, v in t.items())
        return total, {k: float(v.detach()) for k, v in t.items()}