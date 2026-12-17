import json

import numpy as np
import pytest
import torch

from msrresnet_dem.dataset import (DEMPairDataset, build_datasets, check_no_spatial_overlap,
                                   validate_arrays)
from msrresnet_dem.normalization import NormStats
from synthetic import synthetic_npz_arrays


def _cfgs(root):
    cfg = {
        "paths": {"data_root": str(root), "processed": "processed"},
        "regions": {"makassar": {"folder": "Makassar"}},
        "stages": {"sr1": {"scale_factor": 8, "tile_size_hr": 128}},
        "patching": {"subdir": "patches", "stages": {"sr1": "sr1"}},
        "normalization": {"range": 255, "subdir": "normalisasi",
                          "source": {"tahap1": "sr1"}, "files": {"tahap1": "norm_tahap1.json"}},
    }
    tcfg = {"region": "makassar", "stages": {"sr1": {"data_stage": "sr1", "norm": "tahap1", "lr_source": "copy"},
                                             "sr2_cascade": {"data_stage": "sr1", "norm": "tahap1",
                                                             "lr_source": "sr1_pred"}}}
    return cfg, tcfg


def _write_fake_data(root, va_x0=120.0, sumber="sr1_train.npz"):
    pdir = root / "processed" / "Makassar" / "patches"
    ndir = root / "processed" / "Makassar" / "normalisasi"
    pdir.mkdir(parents=True); ndir.mkdir(parents=True)
    tr = synthetic_npz_arrays(4, scale=8, seed=0)
    va = synthetic_npz_arrays(2, scale=8, seed=50, x0=va_x0)
    np.savez(pdir / "sr1_train.npz", **tr, rc=np.zeros((4, 2), np.int32))   # key tambahan diabaikan
    np.savez(pdir / "sr1_val.npz", **va)
    zmin = float(min(tr["lr"].min(), tr["hr"].min())); zmax = float(max(tr["lr"].max(), tr["hr"].max()))
    (ndir / "norm_tahap1.json").write_text(json.dumps(dict(zmin=zmin, zmax=zmax, range=255.0, sumber=sumber)))
    return tr


def test_build_datasets_paths_from_config(tmp_path):
    tr = _write_fake_data(tmp_path)
    cfg, tcfg = _cfgs(tmp_path)
    ds_tr, ds_va, info = build_datasets("sr1", cfg, tcfg)
    assert info["train"] == tmp_path / "processed/Makassar/patches/sr1_train.npz"
    assert len(ds_tr) == 4 and len(ds_va) == 2
    lr1, hr1, m1 = ds_tr[1]
    lr2, hr2, _ = ds_tr[1]
    assert lr1.shape == (1, 16, 16) and hr1.shape == (1, 128, 128) and m1.dtype == torch.bool
    assert lr1.dtype == torch.float32 and torch.equal(hr1, hr2)        # deterministik, tanpa augmentasi
    np.testing.assert_allclose(ds_tr.stats.denormalize(hr1[0].numpy()), tr["hr"][1], atol=1e-3)
    assert 0 <= ds_tr.hr.min() and ds_tr.hr.max() <= 255 + 1e-3        # train tepat di 0–255


def test_build_datasets_rejects_leakage(tmp_path):
    _write_fake_data(tmp_path, va_x0=119.3)       # val menumpuk di lokasi train
    cfg, tcfg = _cfgs(tmp_path)
    with pytest.raises(AssertionError):
        build_datasets("sr1", cfg, tcfg)


def test_build_datasets_rejects_wrong_norm_source(tmp_path):
    _write_fake_data(tmp_path, sumber="sr2_real_train.npz")
    cfg, tcfg = _cfgs(tmp_path)
    with pytest.raises(ValueError):
        build_datasets("sr1", cfg, tcfg)


def test_cascade_not_ready(tmp_path):
    cfg, tcfg = _cfgs(tmp_path)
    with pytest.raises(NotImplementedError):
        build_datasets("sr2_cascade", cfg, tcfg)


@pytest.mark.parametrize("bad", ["uint8", "nan", "sentinel", "ratio"])
def test_contract_rejects(bad):
    a = synthetic_npz_arrays(2, scale=8)
    if bad == "uint8":
        a["hr"] = a["hr"].astype(np.uint8)
    elif bad == "nan":
        a["hr"][0, 0, 0] = np.nan
    elif bad == "sentinel":
        a["lr"][0, 0, 0] = -9999.0
    elif bad == "ratio":
        a["lr"] = a["lr"][:, :8, :8]
    with pytest.raises((TypeError, ValueError)):
        validate_arrays(a, 8)


def test_spatial_leakage_touching_edge_is_ok():
    tr = np.array([[0, 0, 1, 1], [1, 0, 2, 1]], float)
    check_no_spatial_overlap(tr, np.array([[2, 0, 3, 1]], float))          # hanya bersentuhan tepi
    with pytest.raises(AssertionError):
        check_no_spatial_overlap(tr, np.array([[1.5, 0.5, 2.5, 1.5]], float))