"""Dataset pasangan LR–HR untuk training, dibaca dari .npz hasil notebook 08.

KONTRAK FILE  processed/<Wilayah>/patches/<sr1|sr2_real>_<train|val>.npz
    lr         float32 (N, h, w)   elevasi METER, laut = 0,0, tanpa NaN
    hr         float32 (N, H, W)   elevasi METER, H = W = 128
    eval_mask  bool    (N, H, W)   True = piksel valid (darat, bukan anomali)
    bounds     float64 (N, 4)      (lon_min, lat_min, lon_max, lat_max) tiap patch HR
    hr_cell_m  float64 (2,)        (hx, hy) ukuran sel HR dalam meter
Key tambahan (rc, flags, flags_sr1) tidak dipakai di training.

Semua path diturunkan dari configs/data.yaml + configs/train.yaml (tanpa hardcode).
Normalisasi 0–255 dilakukan DI SINI, bukan di file .npz.
"""
from __future__ import annotations

from pathlib import Path

import json
import numpy as np
import torch
from torch.utils.data import Dataset

from .config import data_path, load_config
from .normalization import NormStats

REQUIRED_KEYS = ("lr", "hr", "eval_mask", "bounds", "hr_cell_m")
MIN_ELEV_M = -100.0   # di bawah ini dianggap sentinel NoData yang bocor (dilarang)


def stage_info(stage: str, cfg: dict | None = None, tcfg: dict | None = None) -> dict:
    """Kumpulkan path & parameter satu model training ('sr1' | 'sr2_real' | 'sr2_cascade')."""
    cfg = cfg or load_config("data.yaml")
    tcfg = tcfg or load_config("train.yaml")
    if stage not in tcfg["stages"]:
        raise KeyError(f"stage '{stage}' tidak ada di train.yaml; pilihan: {list(tcfg['stages'])}")
    st = tcfg["stages"][stage]
    if st.get("lr_source", "copy") != "copy":
        raise NotImplementedError(f"{stage}: input dari prediksi SR1 belum dibuat (menunggu SR1 terlatih)")
    data_stage = st["data_stage"]                       # 'sr1' | 'sr2' (kunci di data.yaml)
    region = tcfg["region"]
    proc_dir = data_path(cfg, "processed", cfg["regions"][region]["folder"])
    patch_dir = proc_dir / cfg["patching"]["subdir"]
    npz_name = cfg["patching"]["stages"][data_stage]    # 'sr1' | 'sr2_real'
    NM = cfg["normalization"]
    if NM["source"][st["norm"]] != npz_name:
        raise ValueError(f"{stage}: norm {st['norm']} dihitung dari {NM['source'][st['norm']]}, "
                         f"bukan dari {npz_name} — cek train.yaml")
    return dict(
        stage=stage, region=region, data_stage=data_stage,
        scale=int(cfg["stages"][data_stage]["scale_factor"]),
        tile_hr=int(cfg["stages"][data_stage]["tile_size_hr"]),
        norm_range=float(NM["range"]),
        train=patch_dir / f"{npz_name}_train.npz",
        val=patch_dir / f"{npz_name}_val.npz",
        norm=proc_dir / NM["subdir"] / NM["files"][st["norm"]],
    )


def load_norm(info: dict) -> NormStats:
    stats = NormStats.load(info["norm"])
    if stats.rng != info["norm_range"]:
        raise ValueError(f"range di {info['norm'].name} ({stats.rng}) != data.yaml ({info['norm_range']})")
    meta = json.loads(Path(info["norm"]).read_text())
    if "sumber" in meta and meta["sumber"] != info["train"].name:
        raise ValueError(f"{info['norm'].name} dihitung dari {meta['sumber']}, bukan {info['train'].name}")
    return stats


def load_npz(path, scale: int, tile_hr: int) -> dict:
    with np.load(path) as f:
        missing = [k for k in REQUIRED_KEYS if k not in f]
        if missing:
            raise KeyError(f"{path}: key hilang {missing}")
        d = {k: f[k] for k in REQUIRED_KEYS}
    validate_arrays(d, scale, tile_hr)
    return d


def validate_arrays(d: dict, scale: int, tile_hr: int = 128) -> None:
    lr, hr, m = d["lr"], d["hr"], d["eval_mask"]
    if lr.dtype != np.float32 or hr.dtype != np.float32:
        raise TypeError(f"lr/hr harus float32, dapat {lr.dtype}/{hr.dtype} (hindari uint8/clipping)")
    if lr.ndim != 3 or hr.ndim != 3 or not (len(lr) == len(hr) == len(m)):
        raise ValueError("bentuk lr/hr/eval_mask tidak konsisten")
    if hr.shape[1:] != (tile_hr, tile_hr):
        raise ValueError(f"patch HR {hr.shape[1:]} != ({tile_hr}, {tile_hr})")
    if hr.shape[1] != lr.shape[1] * scale or hr.shape[2] != lr.shape[2] * scale:
        raise ValueError(f"rasio HR/LR {hr.shape[1:]} / {lr.shape[1:]} != {scale}")
    if m.shape != hr.shape or m.dtype != np.bool_:
        raise ValueError("eval_mask harus bool dengan bentuk sama dengan hr")
    if not (np.isfinite(lr).all() and np.isfinite(hr).all()):
        raise ValueError("NaN/inf dalam patch")
    if lr.min() < MIN_ELEV_M or hr.min() < MIN_ELEV_M:
        raise ValueError(f"nilai < {MIN_ELEV_M} m: kemungkinan sentinel negatif tercampur (dilarang)")
    if d["bounds"].shape != (len(hr), 4):
        raise ValueError("bounds harus (N, 4)")
    if np.asarray(d["hr_cell_m"]).shape != (2,):
        raise ValueError("hr_cell_m harus (2,)")


def check_no_spatial_overlap(bounds_a: np.ndarray, bounds_b: np.ndarray, tol: float = 1e-9) -> None:
    """Gagal bila ada patch split A yang beririsan (luas > 0) dengan patch split B (leakage)."""
    a, b = bounds_a[:, None, :], bounds_b[None, :, :]
    ix = np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0])
    iy = np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1])
    hit = (ix > tol) & (iy > tol)
    if hit.any():
        i, j = np.argwhere(hit)[0]
        raise AssertionError(f"Leakage spasial: patch A#{i} beririsan dengan B#{j} ({int(hit.sum())} pasangan)")


class DEMPairDataset(Dataset):
    """Mengembalikan (lr_norm[1,h,w], hr_norm[1,H,W], eval_mask[1,H,W]). Tanpa augmentasi [SEPAKAT]."""

    def __init__(self, arrays: dict, stats: NormStats):
        self.lr = stats.normalize(arrays["lr"].astype(np.float32)).astype(np.float32)
        self.hr = stats.normalize(arrays["hr"].astype(np.float32)).astype(np.float32)
        self.mask = arrays["eval_mask"]
        self.bounds = arrays["bounds"]
        self.hr_cell_m = tuple(float(v) for v in arrays["hr_cell_m"])
        self.stats = stats

    def __len__(self):
        return len(self.hr)

    def __getitem__(self, i):
        return (torch.from_numpy(self.lr[i])[None],
                torch.from_numpy(self.hr[i])[None],
                torch.from_numpy(self.mask[i])[None])


def build_datasets(stage: str, cfg: dict | None = None, tcfg: dict | None = None):
    """Satu pintu untuk notebook/skrip: (train_ds, val_ds, info). Termasuk cek leakage & ukuran sel."""
    info = stage_info(stage, cfg, tcfg)
    stats = load_norm(info)
    tr = load_npz(info["train"], info["scale"], info["tile_hr"])
    va = load_npz(info["val"], info["scale"], info["tile_hr"])
    check_no_spatial_overlap(tr["bounds"], va["bounds"])
    if not np.allclose(tr["hr_cell_m"], va["hr_cell_m"], rtol=1e-6):
        raise ValueError(f"hr_cell_m train {tr['hr_cell_m']} != val {va['hr_cell_m']}")
    return DEMPairDataset(tr, stats), DEMPairDataset(va, stats), info