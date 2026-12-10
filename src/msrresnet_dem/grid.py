"""Grid LR sejajar HR + resampling nearest neighbor (tahap 06; dipakai juga wilayah uji)."""
from __future__ import annotations

from rasterio.transform import Affine

from .anomaly import coarse_index


def lr_grid(t_hr, shape_hr, scale):
    """Grid LR dengan titik asal = HR, sel = scale x sel HR. Return (t_lr, shape_lr, shape_hr_crop)."""
    h, w = shape_hr
    hl, wl = h // scale, w // scale
    t_lr = Affine(t_hr.a * scale, 0.0, t_hr.c, 0.0, t_hr.e * scale, t_hr.f)
    return t_lr, (hl, wl), (hl * scale, wl * scale)


def resample_nearest(src, t_src, t_dst, shape_dst):
    """Ambil piksel sumber yang memuat titik tengah tiap piksel tujuan. Return (array, (r_idx, c_idx))."""
    r, c = coarse_index(t_dst, shape_dst, t_src)
    assert r.min() >= 0 and r.max() < src.shape[0] and c.min() >= 0 and c.max() < src.shape[1], \
        "grid tujuan keluar dari raster sumber"
    return src[r[:, None], c[None, :]], (r, c)