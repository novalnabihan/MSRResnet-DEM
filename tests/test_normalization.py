import json

import numpy as np
import pytest

from msrresnet_dem.normalization import NormStats


def test_roundtrip_and_no_clipping(tmp_path):
    s = NormStats(-9.058, 2361.094)
    z = np.array([-20.0, -9.058, 0.0, 1000.0, 2361.094, 3000.0], dtype=np.float32)
    zn = s.normalize(z)
    assert zn.dtype == np.float32
    assert zn.min() < 0 and zn.max() > 255          # tidak di-clip
    np.testing.assert_allclose(s.denormalize(zn), z, rtol=1e-6, atol=1e-3)


def test_load_json_format_notebook09(tmp_path):
    p = tmp_path / "norm_tahap1.json"
    p.write_text(json.dumps(dict(zmin=-9.058, zmax=2361.094, range=255.0, sumber="sr1_train.npz")))
    s = NormStats.load(p)
    assert s.meters_per_unit == pytest.approx(9.2947, abs=1e-4)


def test_rejects_bad_range():
    with pytest.raises(ValueError):
        NormStats(10.0, 10.0)