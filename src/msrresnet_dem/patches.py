"""Potong patch & kontrak file .npz preprocessing -> training.

Kontrak <stage>_<split>.npz (dibaca demsr/dataset.py):
    lr float32 (N,h,w) meter | hr float32 (N,H,W) meter | eval_mask bool (N,H,W)
    bounds float64 (N,4) (lon_min, lat_min, lon_max, lat_max) | hr_cell_m float64 (2,) (hx, hy)
Key tambahan (diabaikan training): rc (baris,kolom grid patch), flags, flags_sr1.
"""
import numpy as np

REQUIRED_KEYS = ("lr", "hr", "eval_mask", "bounds", "hr_cell_m")


def tiles(arr, rc, T):
    """Patch T x T pada indeks grid rc (N,2); grid mulai pojok kiri atas, tanpa overlap."""
    nr, nc = arr.shape[0] // T, arr.shape[1] // T
    v = arr[:nr * T, :nc * T].reshape(nr, T, nc, T).swapaxes(1, 2)
    return np.ascontiguousarray(v[rc[:, 0], rc[:, 1]])


def bounds_contract(t, rc, T):
    """(lon_min, lat_min, lon_max, lat_max) tiap patch HR, dari transform north-up."""
    lon_min = t.c + rc[:, 1] * T * t.a
    lat_max = t.f + rc[:, 0] * T * t.e
    return np.stack([lon_min, lat_max + T * t.e, lon_min + T * t.a, lat_max], axis=1).astype(np.float64)


def validate_contract(d, scale, hr_size):
    """Cek yang sama dengan demsr/dataset.py (validate_arrays) + ukuran patch."""
    missing = [k for k in REQUIRED_KEYS if k not in d]
    if missing:
        raise KeyError(f"key hilang {missing}")
    lr, hr, m = d["lr"], d["hr"], d["eval_mask"]
    if lr.dtype != np.float32 or hr.dtype != np.float32:
        raise TypeError(f"lr/hr harus float32, dapat {lr.dtype}/{hr.dtype}")
    if lr.ndim != 3 or hr.ndim != 3 or len(lr) != len(hr) or len(hr) != len(m):
        raise ValueError("bentuk lr/hr/eval_mask tidak konsisten")
    if hr.shape[1:] != (hr_size, hr_size):
        raise ValueError(f"patch HR {hr.shape[1:]} != {hr_size}")
    if hr.shape[1] != lr.shape[1] * scale or hr.shape[2] != lr.shape[2] * scale:
        raise ValueError(f"rasio HR/LR != {scale}")
    if m.shape != hr.shape or m.dtype != np.bool_:
        raise ValueError("eval_mask harus bool, bentuk = hr")
    if not (np.isfinite(lr).all() and np.isfinite(hr).all()):
        raise ValueError("NaN/inf dalam patch")
    if lr.min() < -100 or hr.min() < -100:
        raise ValueError("nilai < -100 m (sentinel negatif?)")
    if d["bounds"].shape != (len(hr), 4) or np.asarray(d["hr_cell_m"]).shape != (2,):
        raise ValueError("bounds (N,4) / hr_cell_m (2,) salah bentuk")


def check_no_overlap(a, b, tol=1e-9):
    """Gagal bila ada patch A beririsan (luas > 0) dengan patch B (leakage spasial)."""
    ix = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    iy = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    hit = (ix > tol) & (iy > tol)
    if hit.any():
        raise AssertionError(f"leakage spasial: {int(hit.sum())} pasangan patch beririsan")