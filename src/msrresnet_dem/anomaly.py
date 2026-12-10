"""Deteksi anomali pasangan input (kasar) -> target (halus), tahap 05.

Dipakai notebook 05 (Makassar) dan nanti wilayah uji, dengan parameter configs/data.yaml -> anomaly.
Hasil: raster flag uint8 (bit) di grid target; aturan drop patch diterapkan di tahap patching.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.ndimage import median_filter


def coarse_index(t_fine, shape_fine, t_coarse):
    """Indeks baris/kolom sel grid kasar untuk tiap baris/kolom piksel halus (pakai titik tengah piksel)."""
    h, w = shape_fine
    lon = t_fine.c + (np.arange(w) + 0.5) * t_fine.a
    lat = t_fine.f + (np.arange(h) + 0.5) * t_fine.e
    r = np.floor((lat - t_coarse.f) / t_coarse.e).astype(np.int64)
    c = np.floor((lon - t_coarse.c) / t_coarse.a).astype(np.int64)
    return r, c


def mean_to_coarse(arr, r_idx, c_idx, shape):
    """Rata-rata piksel halus (abaikan NaN) ke tiap sel kasar. Return (rata2 float32, jumlah piksel valid)."""
    assert np.all(np.diff(r_idx) >= 0) and np.all(np.diff(c_idx) >= 0), "indeks harus monoton"
    assert np.array_equal(np.unique(r_idx), np.arange(shape[0])), "ada baris kasar tanpa piksel halus"
    assert np.array_equal(np.unique(c_idx), np.arange(shape[1])), "ada kolom kasar tanpa piksel halus"
    r_st = np.searchsorted(r_idx, np.arange(shape[0]))
    c_st = np.searchsorted(c_idx, np.arange(shape[1]))
    ok = np.isfinite(arr)
    s = np.add.reduceat(np.add.reduceat(np.where(ok, arr, 0).astype(np.float64), r_st, axis=0), c_st, axis=1)
    n = np.add.reduceat(np.add.reduceat(ok.astype(np.float32), r_st, axis=0), c_st, axis=1)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan).astype(np.float32), n


def spike_residual(dem, sea, win):
    """Residu piksel terhadap median tetangga (jendela win x win); laut & NaN -> NaN."""
    filled = np.where(np.isfinite(dem), dem, 0).astype(np.float32)
    res = filled - median_filter(filled, size=win, mode="nearest")
    res[sea | ~np.isfinite(dem)] = np.nan
    return res


def drop_small(mask, n_px):
    """Buang gumpalan (8-tetangga) yang ukurannya < n_px."""
    if n_px <= 1:
        return mask.copy()
    lab, _ = ndimage.label(mask, structure=np.ones((3, 3), bool))
    size = np.bincount(lab.ravel())
    keep = size >= n_px
    keep[0] = False
    return keep[lab]


def wbm_component(wbm, t_wbm, seed_lonlat, cls):
    """Satu komponen terhubung (4-tetangga) kelas `cls` di WBM yang memuat titik seed (lon, lat)."""
    lon, lat = seed_lonlat
    r, c = int((lat - t_wbm.f) / t_wbm.e), int((lon - t_wbm.c) / t_wbm.a)
    assert wbm[r, c] == cls, f"seed {seed_lonlat} bukan kelas {cls} (kelas={wbm[r, c]})"
    lab, _ = ndimage.label(wbm == cls)
    return lab == lab[r, c]


def pair_flags(inp, sea_in, t_in, tgt, sea_tgt, t_tgt, *, lr_diff_m, spike_m_in, spike_m_tgt,
               win_in, win_tgt, min_cluster_px, min_elev_m, flags, zone=None):
    """Raster flag anomali (uint8, bit) di grid TARGET untuk satu pasangan input -> target."""
    r_idx, c_idx = coarse_index(t_tgt, tgt.shape, t_in)
    up = lambda m: m[r_idx[:, None], c_idx[None, :]]                     # grid input -> grid target
    tgt_mean, n = mean_to_coarse(tgt, r_idx, c_idx, inp.shape)
    dlr = tgt_mean - inp
    dlr[sea_in] = np.nan
    a = up(np.abs(np.nan_to_num(dlr)) > lr_diff_m) & ~sea_tgt                                   # (a)
    sp_in = np.abs(np.nan_to_num(spike_residual(inp, sea_in, win_in))) > spike_m_in
    sp_tgt = np.abs(np.nan_to_num(spike_residual(tgt, sea_tgt, win_tgt))) > spike_m_tgt
    b = (up(sp_in) | sp_tgt) & ~sea_tgt                                                          # (b)
    keep = drop_small(a | b, min_cluster_px)                                                     # (c)
    out = np.zeros(tgt.shape, np.uint8)
    out[keep & a] |= flags["lr_diff"]
    out[keep & b] |= flags["spike"]
    if zone is not None:
        out[zone] |= flags["zone"]                                                               # (d)
    below = (tgt < min_elev_m) & ~sea_tgt                                                        # (e) target saja
    out[below] |= flags["below_min"]
    info = dict(n_per_cell=(float(n.min()), float(np.median(n)), float(n.max())),
                n_a=int(a.sum()), n_b=int(b.sum()), n_keep=int(keep.sum()), n_below=int(below.sum()))
    return out, dlr, info


def tile_reduce(b, T, how):
    nr, nc = b.shape[0] // T, b.shape[1] // T
    x = b[:nr * T, :nc * T].reshape(nr, T, nc, T)
    return {"any": x.any(axis=(1, 3)), "all": x.all(axis=(1, 3)), "mean": x.mean(axis=(1, 3))}[how]


def patch_drop(flags_arr, sea, T, frac_max, soft_bits, hard_bits):
    """Patch dibuang bila fraksi piksel ber-flag lunak > frac_max ATAU ada >= 1 piksel ber-flag keras.
    Patch yang 100% laut tidak dihitung. Return (kena, darat) per patch."""
    darat = ~tile_reduce(sea, T, "all")
    frac = tile_reduce((flags_arr & soft_bits) > 0, T, "mean")
    hard = tile_reduce((flags_arr & hard_bits) > 0, T, "any")
    return ((frac > frac_max) | hard) & darat, darat