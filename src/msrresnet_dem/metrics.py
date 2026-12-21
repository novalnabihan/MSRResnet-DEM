"""Metrik validasi bermask, diakumulasi GLOBAL atas piksel valid (bukan rata-rata per patch).

* RMSE/MAE dalam meter; pemilihan checkpoint = RMSE validasi terendah [SEPAKAT].
* PSNR dari MSE skala ternormalisasi 0-255, MAX = 255 [SEPAKAT].
* SSIM dan metrik slope bermask disiapkan di tahap evaluasi (pedoman 8.4).
"""
from __future__ import annotations

import math

import torch


class MaskedAccumulator:
    def __init__(self, meters_per_unit: float, max_val: float = 255.0):
        self.mpu = float(meters_per_unit)
        self.max_val = float(max_val)
        self.sse = 0.0   # skala 0-255, dijumlah dalam float64
        self.sae = 0.0
        self.n = 0

    @torch.no_grad()
    def update(self, sr_norm, hr_norm, mask):
        d = (sr_norm.double() - hr_norm.double())[mask.bool()]
        self.sse += float((d * d).sum())
        self.sae += float(d.abs().sum())
        self.n += int(d.numel())

    def result(self) -> dict:
        if self.n == 0:
            return {"rmse_m": float("nan"), "mae_m": float("nan"), "psnr": float("nan"), "n_valid": 0}
        mse_n = self.sse / self.n
        return {
            "rmse_m": math.sqrt(mse_n) * self.mpu,
            "mae_m": self.sae / self.n * self.mpu,
            "psnr": 10 * math.log10(self.max_val ** 2 / mse_n) if mse_n > 0 else float("inf"),
            "n_valid": self.n,
        }