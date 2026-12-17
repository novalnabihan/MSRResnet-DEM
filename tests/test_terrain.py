import math

import numpy as np
import pytest
import torch

from msrresnet_dem import terrain

H = 30.0


def grid(n=21, h=H):
    # baris 0 = utara -> y menurun ke bawah
    j, i = np.meshgrid(np.arange(n), np.arange(n))
    x = (j - n // 2) * h
    y = -(i - n // 2) * h
    return x, y


def t64(a):
    return torch.from_numpy(np.asarray(a, dtype=np.float64))[None, None]


def test_plane_slope_exact():
    x, y = grid()
    a, b = 0.3, -0.4  # gradien 0.5 -> atan(0.5)
    s = terrain.slope_deg(t64(a * x + b * y), H, H, eps=0)
    assert torch.allclose(s, torch.full_like(s, math.degrees(math.atan(0.5))), atol=1e-9)


def test_derivative_signs_and_s():
    x, y = grid()
    d = terrain.evans_derivatives(t64(2 * x + 3 * y + 0.5 * x * y), H, H)
    c = (slice(None), slice(None), 9, 9)  # piksel tengah (x=y=0)
    assert d["p"][c].item() == pytest.approx(2)
    assert d["q"][c].item() == pytest.approx(3)
    assert d["s"][c].item() == pytest.approx(0.5)


def test_quadratic_exact_rt():
    x, y = grid()
    z = 0.5 * 0.002 * x ** 2 + 0.5 * -0.003 * y ** 2
    d = terrain.evans_derivatives(t64(z), H, H)
    assert torch.allclose(d["r"], torch.full_like(d["r"], 0.002))
    assert torch.allclose(d["t"], torch.full_like(d["t"], -0.003))


def analytic_curv(p, q, r, s, t):
    g2 = p * p + q * q
    kn = -(p * p * r + 2 * p * q * s + q * q * t) / (g2 * (1 + g2) ** 1.5)
    kt = -(q * q * r - 2 * p * q * s + p * p * t) / (g2 * (1 + g2) ** 0.5)
    return kn, kt


def test_curvature_matches_minar_on_quadratic_surface():
    x, y = grid()
    r0, t0, s0, p0, q0 = 0.004, -0.002, 0.001, 0.2, 0.3
    z = 0.5 * r0 * x ** 2 + 0.5 * t0 * y ** 2 + s0 * x * y + p0 * x + q0 * y
    kn, kt = terrain.curvatures(t64(z), H, H, eps=0)
    xi, yi = x[1:-1, 1:-1], y[1:-1, 1:-1]
    p = p0 + r0 * xi + s0 * yi
    q = q0 + t0 * yi + s0 * xi
    kn_a, kt_a = analytic_curv(p, q, r0, s0, t0)
    np.testing.assert_allclose(kn[0, 0].numpy(), kn_a, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(kt[0, 0].numpy(), kt_a, rtol=1e-9, atol=1e-15)


def test_printed_jiang_formula_differs_when_t_nonzero():
    """Rumus (3)-(4) tercetak memakai r di posisi t: untuk permukaan dengan r=0, t!=0
    rumus tercetak memberi 0, padahal kurvatur sebenarnya tidak nol."""
    x, y = grid()
    z = 0.2 * x + 0.5 * -0.004 * y ** 2   # r=0, t=-0.004
    kn, kt = terrain.curvatures(t64(z), H, H, eps=0)
    d = terrain.evans_derivatives(t64(z), H, H)
    p, q, r, s = d["p"], d["q"], d["r"], d["s"]
    g2 = p * p + q * q
    kn_print = -(p * p * r + 2 * p * q * s + q * q * r) / (g2 * (1 + g2) ** 1.5)
    assert torch.allclose(kn_print, torch.zeros_like(kn_print))
    assert kn.abs().max() > 1e-4 or kt.abs().max() > 1e-4


def test_flat_sea_is_zero_and_gradients_finite():
    z = torch.zeros(2, 1, 16, 16, requires_grad=True)
    s = terrain.slope_deg(z, H, H)
    c = terrain.total_curvature(z, H, H)
    assert torch.all(s.abs() < 1e-2) and torch.all(c == 0)
    (s.sum() + c.sum()).backward()
    assert torch.isfinite(z.grad).all()


def test_output_is_valid_window_only():
    z = torch.randn(1, 1, 128, 128)
    assert terrain.slope_deg(z, H, H).shape[-2:] == (126, 126)