import json

import numpy as np
import pytest
import torch
import yaml

from msrresnet_dem.config import REPO_ROOT
from msrresnet_dem.dataset import build_datasets
from msrresnet_dem.train import Trainer, load_generator, validate
from test_dataset import _cfgs, _write_fake_data

TCFG = yaml.safe_load((REPO_ROOT / "configs" / "train.yaml").read_text())
SMALL = {"model": {"nf": 8, "nb": 1, "d_nf": 8},
         "train": {"batch_size": 2, "epochs": 3, "pretrain_epochs": 1, "device": "cpu", "num_workers": 0}}


def _setup(tmp_path):
    _write_fake_data(tmp_path)
    cfg, tcfg = _cfgs(tmp_path)
    cfg["paths"]["runs"] = "runs"
    tcfg = {**TCFG, **tcfg}            # stages/region dari data uji, model/loss/train dari train.yaml
    return cfg, tcfg


def test_smoke_fit_warmup_then_gan(tmp_path):
    cfg, tcfg = _setup(tmp_path)
    t = Trainer("sr1", "smoke", cfg, tcfg, overrides=SMALL, vgg_pretrained=False)
    hist = t.fit()
    assert [h["warmup"] for h in hist] == [True, False, False]
    assert "train_d" in hist[1] and "train_slope" in hist[1]
    assert all(np.isfinite(h["val_rmse_m"]) for h in hist)
    rd = tmp_path / "runs" / "sr1" / "smoke"
    for f in ("config.json", "history.jsonl", "last.pt", "best_G.pt"):
        assert (rd / f).exists()
    assert len((rd / "history.jsonl").read_text().splitlines()) == 3
    assert json.loads((rd / "config.json").read_text())["norm"]["range"] == 255.0


def test_best_checkpoint_reproduces_val_rmse(tmp_path):
    cfg, tcfg = _setup(tmp_path)
    t = Trainer("sr1", "smoke", cfg, tcfg, overrides=SMALL, vgg_pretrained=False)
    t.fit()
    G, meta = load_generator(t.run_dir / "best_G.pt")
    r = validate(G, t.val_dl, t.mpu, torch.device("cpu"))
    assert r["rmse_m"] == pytest.approx(min(h["val_rmse_m"] for h in t.history), rel=1e-6)
    assert meta["scale"] == 8


def test_resume_continues_epochs(tmp_path):
    cfg, tcfg = _setup(tmp_path)
    Trainer("sr1", "r", cfg, tcfg, overrides=SMALL, vgg_pretrained=False).fit(epochs=2)
    t2 = Trainer("sr1", "r", cfg, tcfg, overrides=SMALL, resume=True, vgg_pretrained=False)
    assert t2.start_epoch == 2
    hist = t2.fit(epochs=3)
    assert [h["epoch"] for h in hist] == [0, 1, 2]


def test_existing_run_protected(tmp_path):
    cfg, tcfg = _setup(tmp_path)
    Trainer("sr1", "x", cfg, tcfg, overrides=SMALL, vgg_pretrained=False)
    with pytest.raises(FileExistsError):
        Trainer("sr1", "x", cfg, tcfg, overrides=SMALL, vgg_pretrained=False)