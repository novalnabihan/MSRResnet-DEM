"""Loader config terpusat. Satu-satunya tempat path dibangun."""
from __future__ import annotations
import os
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]   # .../MSRResnet-DEM
RASTER_SUFFIXES = {".tif", ".tiff"}


def load_config(name: str = "data.yaml") -> dict:
    with open(REPO_ROOT / "configs" / name) as f:
        cfg = yaml.safe_load(f)
    if "paths" in cfg:   # hanya data.yaml yang punya paths; train.yaml tidak
        cfg["paths"]["data_root"] = os.environ.get("MSRDEM_DATA_ROOT", cfg["paths"]["data_root"])
    return cfg


def data_path(cfg: dict, key: str, *parts) -> Path:
    """data_path(cfg, 'raw', 'Makassar') -> <data_root>/raw/Makassar"""
    return Path(cfg["paths"]["data_root"]) / cfg["paths"][key] / Path(*parts)


def raw_file(cfg: dict, region: str, product: str) -> Path:
    folder = data_path(cfg, "raw", cfg["regions"][region]["folder"])
    stem = cfg["raw_files"][region][product]
    hits = [p for p in folder.glob(f"{stem}.*") if p.suffix.lower() in RASTER_SUFFIXES]
    if len(hits) != 1:
        raise FileNotFoundError(f"{folder}/{stem}.tif: ditemukan {len(hits)} file {hits}")
    return hits[0]