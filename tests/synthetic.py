"""Pembangkit data DEM sintetis untuk unit test (bukan data asli)."""
from __future__ import annotations

import numpy as np


def synthetic_dem(n=128, seed=0, zmax=1500.0, sea_frac=0.25):
    """Bukit gaussian + lereng; kolom kiri sebagai laut (0,0 m). Satuan meter, float32."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    z = np.zeros((n, n))
    for _ in range(6):
        cx, cy = rng.uniform(0, n, 2)
        s = rng.uniform(n / 12, n / 4)
        z += rng.uniform(0.2, 1.0) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))
    z = z / z.max() * zmax + rng.normal(0, 1.0, z.shape)
    sea = x < sea_frac * n
    z[sea] = 0.0
    z[~sea] = np.maximum(z[~sea], 0.5)  # darat > 0
    return z.astype(np.float32), sea


def synthetic_npz_arrays(n_patches=8, scale=8, hr=128, seed=0, x0=119.3, cell_deg=1 / 3600):
    """Kontrak .npz: lr/hr meter float32, eval_mask bool, bounds, hr_cell_m."""
    lrs, hrs, masks, bounds = [], [], [], []
    side = hr * cell_deg
    for i in range(n_patches):
        z, sea = synthetic_dem(hr, seed + i, sea_frac=0.25 if i % 2 == 0 else 0.0)
        hrs.append(z)
        lrs.append(z[scale // 2::scale, scale // 2::scale].copy())  # nearest-neighbor
        masks.append(~sea)
        bounds.append((x0 + i * side, -5.0 - side, x0 + (i + 1) * side, -5.0))
    return {
        "lr": np.stack(lrs).astype(np.float32),
        "hr": np.stack(hrs).astype(np.float32),
        "eval_mask": np.stack(masks),
        "bounds": np.asarray(bounds, dtype=np.float64),
        "hr_cell_m": np.asarray([30.74, 30.71]),
    }