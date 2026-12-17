"""Turunan medan untuk loss (torch, differentiable) dan evaluasi.

Turunan: polinomial kuadrat least-squares jendela 3x3 (Evans, 1979)
    z = r x^2/2 + t y^2/2 + s x y + p x + q y + z0
Indeks jendela (baris 0 = utara):
    z1 z2 z3
    z4 z5 z6
    z7 z8 z9
x ke timur, y ke utara.
    p = (z3+z6+z9 - z1-z4-z7) / (6 hx)
    q = (z1+z2+z3 - z7-z8-z9) / (6 hy)
    r = (z1+z3+z4+z6+z7+z9 - 2(z2+z5+z8)) / (3 hx^2)
    t = (z1+z2+z3+z7+z8+z9 - 2(z4+z5+z6)) / (3 hy^2)
    s = (z3+z7 - z1-z9) / (4 hx hy)

Kurvatur (Minár et al., 2020; Krcho 1973/Evans 1979), BUKAN rumus tercetak
Jiang et al. (2023) yang memuat r pada posisi t:
    k_n (profil)      = -(p^2 r + 2pqs + q^2 t) / ((p^2+q^2+eps) (1+p^2+q^2)^{3/2})
    k_t (tangensial)  = -(q^2 r - 2pqs + p^2 t) / ((p^2+q^2+eps) (1+p^2+q^2)^{1/2})
    C_total = k_n * k_t   (rumus (5) paper)

Semua fungsi menerima elevasi dalam METER (B,1,H,W) dan mengembalikan peta
(B,1,H-2,W-2): hanya jendela 3x3 penuh di dalam patch (tanpa padding).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_K = {
    "p": [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]],
    "q": [[1, 1, 1], [0, 0, 0], [-1, -1, -1]],
    "r": [[1, -2, 1], [1, -2, 1], [1, -2, 1]],
    "t": [[1, 1, 1], [-2, -2, -2], [1, 1, 1]],
    "s": [[-1, 0, 1], [0, 0, 0], [1, 0, -1]],
}


def evans_derivatives(z: torch.Tensor, hx: float, hy: float):
    """Kembalikan dict p, q, r, s, t. z: (B,1,H,W) meter."""
    if z.dim() != 4 or z.shape[1] != 1:
        raise ValueError("z harus (B,1,H,W)")
    w = torch.tensor([_K[k] for k in "pqrts"], dtype=z.dtype, device=z.device).unsqueeze(1)
    d = F.conv2d(z, w)  # (B,5,H-2,W-2), cross-correlation = jendela apa adanya
    p, q, r, t, s = d.split(1, dim=1)
    return {
        "p": p / (6 * hx),
        "q": q / (6 * hy),
        "r": r / (3 * hx * hx),
        "t": t / (3 * hy * hy),
        "s": s / (4 * hx * hy),
    }


def slope_deg(z: torch.Tensor, hx: float, hy: float, eps: float = 1e-8) -> torch.Tensor:
    """Kemiringan (derajat). eps di dalam sqrt mencegah gradien NaN saat p=q=0 (laut 0 m)."""
    d = evans_derivatives(z, hx, hy)
    g = torch.sqrt(d["p"] ** 2 + d["q"] ** 2 + eps)
    return torch.rad2deg(torch.atan(g))


def curvatures(z: torch.Tensor, hx: float, hy: float, eps: float = 1e-4):
    """Kembalikan (k_n, k_t) dalam 1/m."""
    d = evans_derivatives(z, hx, hy)
    p, q, r, s, t = d["p"], d["q"], d["r"], d["s"], d["t"]
    g2 = p * p + q * q
    w = 1.0 + g2
    k_n = -(p * p * r + 2 * p * q * s + q * q * t) / ((g2 + eps) * w ** 1.5)
    k_t = -(q * q * r - 2 * p * q * s + p * p * t) / ((g2 + eps) * torch.sqrt(w))
    return k_n, k_t


def total_curvature(z: torch.Tensor, hx: float, hy: float, eps: float = 1e-4) -> torch.Tensor:
    """C_total = k_n * k_t (1/m^2)."""
    k_n, k_t = curvatures(z, hx, hy, eps)
    return k_n * k_t


def slope_deg_numpy(z, hx: float, hy: float):
    """Versi numpy (float64) untuk evaluasi; tanpa eps (tidak ada gradien)."""
    import numpy as np
    zt = torch.from_numpy(np.asarray(z, dtype=np.float64))[None, None]
    d = evans_derivatives(zt, hx, hy)
    g = torch.sqrt(d["p"] ** 2 + d["q"] ** 2)
    return torch.rad2deg(torch.atan(g))[0, 0].numpy()


RAD2DEG = 180.0 / math.pi