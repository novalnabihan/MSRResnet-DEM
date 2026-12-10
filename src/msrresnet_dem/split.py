"""Grid patch & pembagian train/val blok spasial (tahap 07–08)."""
from __future__ import annotations

import numpy as np


def patch_bounds(t, T, nr, nc):
    """Batas tiap patch: array (nr, nc, 4) = (lon_kiri, lon_kanan, lat_bawah, lat_atas). Grid mulai pojok kiri atas."""
    lon0 = t.c + np.arange(nc) * T * t.a
    lat_top = t.f + np.arange(nr) * T * t.e
    b = np.empty((nr, nc, 4))
    b[..., 0] = lon0[None, :]
    b[..., 1] = (lon0 + T * t.a)[None, :]
    b[..., 2] = (lat_top + T * t.e)[:, None]
    b[..., 3] = lat_top[:, None]
    return b


def inside(b, box, eps=1e-9):
    """Patch seluruhnya di dalam box (lon0, lon1, lat_bawah, lat_atas)."""
    return (b[..., 0] >= box[0] - eps) & (b[..., 1] <= box[1] + eps) & (b[..., 2] >= box[2] - eps) & (b[..., 3] <= box[3] + eps)


def overlaps(b, box, eps=1e-9):
    """Patch beririsan (luas > 0) dengan box."""
    return (b[..., 0] < box[1] - eps) & (b[..., 1] > box[0] + eps) & (b[..., 2] < box[3] - eps) & (b[..., 3] > box[2] + eps)


def assign(bounds, sea_only, drop_anom, val_boxes, codes, valid_box=None):
    """Kode per patch. val_boxes = daftar box. Prioritas: laut > luar cakupan > anomali > memotong batas val > val/train."""
    code = np.full(bounds.shape[:2], codes["train"], np.uint8)
    v_in = np.zeros(bounds.shape[:2], bool); v_ov = np.zeros(bounds.shape[:2], bool)
    for box in val_boxes:
        v_in |= inside(bounds, box); v_ov |= overlaps(bounds, box)
    code[v_in] = codes["val"]
    code[v_ov & ~v_in] = codes["drop_batas"]
    code[drop_anom] = codes["drop_anomali"]
    if valid_box is not None:
        code[~inside(bounds, valid_box)] = codes["drop_luar_sr1"]
    code[sea_only] = codes["laut"]
    return code