"""Normalisasi global 0–255 untuk training [SEPAKAT, pedoman 4.1].

    Z_norm = 255 (Z - Zmin) / (Zmax - Zmin)        Z = Z_norm / 255 (Zmax - Zmin) + Zmin

* Zmin/Zmax TIDAK dihitung di sini. Nilainya dibaca dari norm_tahap{1,2}.json
  buatan notebook 09 (train Makassar, LR ∪ HR, setelah patch anomali dibuang).
* Tanpa clipping: nilai di luar Zmin–Zmax boleh < 0 atau > 255.
* Selalu float. Tidak pernah dikonversi ke uint8.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class NormStats:
    zmin: float
    zmax: float
    rng: float = 255.0

    def __post_init__(self):
        if not (np.isfinite(self.zmin) and np.isfinite(self.zmax)) or self.zmax <= self.zmin:
            raise ValueError(f"zmin/zmax tidak valid: {self.zmin}, {self.zmax}")

    @property
    def meters_per_unit(self) -> float:
        """1 satuan ternormalisasi = berapa meter (tahap 1 ≈ 9,29 m; tahap 2 ≈ 10,55 m)."""
        return (self.zmax - self.zmin) / self.rng

    def normalize(self, z):
        """Meter -> 0–255. Bisa untuk numpy maupun torch."""
        return (z - self.zmin) * (self.rng / (self.zmax - self.zmin))

    def denormalize(self, zn):
        """0–255 -> meter. Bisa untuk numpy maupun torch (gradien tetap mengalir)."""
        return zn * ((self.zmax - self.zmin) / self.rng) + self.zmin

    @classmethod
    def load(cls, path) -> "NormStats":
        d = json.loads(Path(path).read_text())
        return cls(float(d["zmin"]), float(d["zmax"]), float(d.get("range", 255.0)))