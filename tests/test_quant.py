import numpy as np
import pytest

from oia import quant


def test_roundtrip_error_is_at_most_half_a_step():
    x = np.random.default_rng(0).normal(0, 1, (64, 32)).astype(np.float32)
    q, s = quant.quantize_tensor(x)
    assert q.dtype == np.int8 and q.min() >= -127
    assert np.max(np.abs(quant.dequantize(q, s) - x)) <= s / 2 + 1e-7


def test_per_channel_never_worse_than_per_tensor():
    rng = np.random.default_rng(1)
    w = rng.normal(0, 1, (64, 16)) * np.exp(rng.normal(0, 1.5, 16))   # channels of very different size
    e_t = quant.sqnr_db(w, quant.fake_quant(w, 8, None))
    e_c = quant.sqnr_db(w, quant.fake_quant(w, 8, 0))
    assert e_c > e_t + 3


def test_sqnr_grows_about_6_db_per_bit():
    x = np.random.default_rng(2).uniform(-1, 1, 100_000)
    s6, s8 = (quant.sqnr_db(x, quant.fake_quant(x, b)) for b in (6, 8))
    assert s8 - s6 == pytest.approx(12.04, abs=0.5)


def test_integer_matmul_matches_scaled_float():
    rng = np.random.default_rng(3)
    x, w = rng.normal(size=(8, 20)), rng.normal(size=(20, 5))
    qx, sx = quant.quantize_tensor(x)
    qw, sw = quant.quantize_tensor(w, axis=0)
    acc = qx.astype(np.int32) @ qw.astype(np.int32)
    assert np.allclose(acc * sx * sw, quant.dequantize(qx, sx) @ quant.dequantize(qw, sw), atol=1e-5)


def test_requantize_saturates():
    acc = np.array([10**9, -10**9, 0], dtype=np.int64)
    out = quant.requantize(acc, np.float32(1), np.float32(1), np.float32(1))
    assert out.tolist() == [127, -127, 0]
