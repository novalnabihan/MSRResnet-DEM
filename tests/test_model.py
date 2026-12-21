import torch
import torch.nn.functional as F

from msrresnet_dem.model import DiscriminatorVGG128, MSRResNet


def test_shapes_sr1_sr2():
    g8 = MSRResNet(nf=16, nb=2, upscale=8)
    g4 = MSRResNet(nf=16, nb=2, upscale=4)
    assert g8(torch.randn(2, 1, 16, 16)).shape == (2, 1, 128, 128)
    assert g4(torch.randn(2, 1, 32, 32)).shape == (2, 1, 128, 128)
    assert sum(isinstance(m, torch.nn.PixelShuffle) for m in g8.modules()) == 3
    assert sum(isinstance(m, torch.nn.PixelShuffle) for m in g4.modules()) == 2


def test_global_skip_is_interpolated_lr():
    g = MSRResNet(nf=8, nb=1, upscale=8, skip_mode="bilinear")
    torch.nn.init.zeros_(g.conv_last.weight)
    torch.nn.init.zeros_(g.conv_last.bias)
    x = torch.rand(1, 1, 16, 16) * 255
    ref = F.interpolate(x, scale_factor=8, mode="bilinear", align_corners=False)
    assert torch.allclose(g(x), ref)


def test_no_clamp_output_float():
    g = MSRResNet(nf=8, nb=1, upscale=4)
    y = g(torch.full((1, 1, 32, 32), 300.0))
    assert y.dtype == torch.float32 and y.max() > 255


def test_discriminator():
    d = DiscriminatorVGG128(1, nf=8)
    assert d(torch.randn(3, 1, 128, 128)).shape == (3, 1)


def test_build_from_train_yaml_dict():
    from msrresnet_dem.model import build_discriminator, build_generator
    mcfg = {"nf": 8, "nb": 1, "act": "relu", "skip_mode": "bilinear", "d_nf": 8}
    assert build_generator(mcfg, 8)(torch.randn(1, 1, 16, 16)).shape == (1, 1, 128, 128)
    assert build_generator(mcfg, 4)(torch.randn(1, 1, 32, 32)).shape == (1, 1, 128, 128)
    assert build_discriminator(mcfg)(torch.randn(2, 1, 128, 128)).shape == (2, 1)