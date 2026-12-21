import numpy as np
import pytest
import torch
import yaml

from msrresnet_dem.config import REPO_ROOT
from msrresnet_dem.losses import GANLoss, GeneratorLoss, VGGFeature
from msrresnet_dem.metrics import MaskedAccumulator
from msrresnet_dem.model import MSRResNet
from msrresnet_dem.normalization import NormStats
from synthetic import synthetic_npz_arrays

LCFG = yaml.safe_load((REPO_ROOT / "configs" / "train.yaml").read_text())["loss"]


def _batch():
    a = synthetic_npz_arrays(4, scale=8)
    st = NormStats(float(min(a["lr"].min(), a["hr"].min())), float(max(a["lr"].max(), a["hr"].max())))
    lr = torch.from_numpy(st.normalize(a["lr"]))[:, None]
    hr = torch.from_numpy(st.normalize(a["hr"]))[:, None]
    m = torch.from_numpy(a["eval_mask"])[:, None]
    return st, lr, hr, m, tuple(a["hr_cell_m"])


def test_elev_is_mse_in_meters():
    st, lr, hr, _, cell = _batch()
    crit = GeneratorLoss(LCFG, st, *cell, vgg_pretrained=False)
    sr = hr + 1.0 / st.meters_per_unit * 2.0            # geser seragam 2 m
    assert crit.terms(sr, hr)["elev"].item() == pytest.approx(4.0, rel=1e-3)   # 2^2 m^2
    assert crit.terms(sr, hr)["slope"].item() < 1e-6    # geser seragam tidak mengubah lereng


def test_all_five_terms_finite_and_backprop():
    st, lr, hr, _, cell = _batch()
    g = MSRResNet(nf=8, nb=1, upscale=8)
    crit = GeneratorLoss(LCFG, st, *cell, vgg_pretrained=False)
    total, logs = crit(g(lr), hr, d_fake=torch.zeros(4, 1))
    assert set(logs) == {"gan", "elev", "slope", "curv", "perc"}
    assert all(np.isfinite(v) for v in logs.values())
    total.backward()
    assert all(torch.isfinite(p.grad).all() for p in g.parameters() if p.grad is not None)


def test_perfect_prediction_zero_content_losses():
    st, _, hr, _, cell = _batch()
    t = GeneratorLoss(LCFG, st, *cell, vgg_pretrained=False).terms(hr.clone(), hr)
    assert all(v.item() < 1e-10 for v in t.values())


def test_vgg_input_no_imagenet_norm():
    v = VGGFeature(layer=1, pretrained=False)
    assert not hasattr(v, "mean")
    x = torch.full((1, 1, 8, 8), 255.0)
    ref = v.features(torch.ones(1, 3, 8, 8))           # 255/255 = 1, langsung ke VGG
    assert torch.allclose(v(x), ref)


def test_gan_vanilla():
    g = GANLoss()
    big = torch.full((2, 1), 20.0)
    assert g.generator(big).item() < 1e-6              # D yakin "asli" -> loss G ~0
    assert g.discriminator(big, -big).item() < 1e-6


def test_metrics_match_manual_meters():
    st, _, hr, m, _ = _batch()
    sr = hr + 3.0 / st.meters_per_unit                  # galat 3 m di semua piksel
    acc = MaskedAccumulator(st.meters_per_unit)
    acc.update(sr[:2], hr[:2], m[:2]); acc.update(sr[2:], hr[2:], m[2:])
    r = acc.result()
    assert r["rmse_m"] == pytest.approx(3.0, rel=1e-5) and r["mae_m"] == pytest.approx(3.0, rel=1e-5)
    assert r["n_valid"] == int(m.sum())