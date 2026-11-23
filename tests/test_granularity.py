import numpy as np
import pytest

from quant import (
    bits_per_weight,
    dequantize_weight,
    fake_quantize,
    group_scales,
    mse,
    quantize_symmetric,
    quantize_weight,
)

RNG = np.random.default_rng(1)


def rows_with_different_ranges(rows=32, cols=64):
    w = RNG.normal(size=(rows, cols))
    return w * np.exp(RNG.normal(size=(rows, 1)))      # each row has its own range


def test_scales_shape():
    w = RNG.normal(size=(8, 64))
    assert group_scales(w, 4).shape == (8, 1)
    assert group_scales(w, 4, group_size=16).shape == (8, 4)


def test_group_size_must_divide_columns():
    with pytest.raises(ValueError):
        group_scales(RNG.normal(size=(4, 10)), 4, group_size=3)


def test_one_row_per_channel_matches_per_tensor():
    # a single row quantized per channel = that row quantized per tensor
    w = RNG.normal(size=(1, 128))
    per_tensor = quantize_symmetric(w, 4).dequantize()
    assert np.allclose(fake_quantize(w, 4), per_tensor, atol=1e-6)


def test_absmax_error_bounded_by_half_a_step():
    w = rows_with_different_ranges()
    q, scales = quantize_weight(w, 4, group_size=16)
    step = np.repeat(scales, 16, axis=1)
    assert np.all(np.abs(w - dequantize_weight(q, scales)) <= step / 2 + 1e-6)


def test_per_channel_beats_per_tensor_when_rows_differ():
    w = rows_with_different_ranges()
    err_tensor = mse(w, quantize_symmetric(w, 4).dequantize())
    err_channel = mse(w, fake_quantize(w, 4))
    assert err_channel < err_tensor


def test_smaller_groups_reduce_the_error():
    w = rows_with_different_ranges()
    errs = [mse(w, fake_quantize(w, 4, group_size=g)) for g in (64, 32, 16, 8)]
    assert errs == sorted(errs, reverse=True)


def test_mse_clip_never_worse_than_absmax():
    # ratio 1.0 is in the search grid, so the search cannot lose
    w = rows_with_different_ranges()
    for bits in (3, 4, 8):
        assert mse(w, fake_quantize(w, bits, clip="mse")) <= mse(w, fake_quantize(w, bits)) + 1e-12


def test_codes_stay_in_range_with_clipping():
    w = RNG.standard_t(df=3, size=(16, 64))            # heavy tails
    q, _ = quantize_weight(w, 4, clip="mse")
    assert q.min() >= -7 and q.max() <= 7


def test_zero_matrix():
    assert np.all(fake_quantize(np.zeros((4, 8)), 4, group_size=4) == 0)


def test_bits_per_weight():
    assert bits_per_weight(4096, 4) == pytest.approx(4 + 16 / 4096)
    assert bits_per_weight(4096, 4, group_size=32) == 4.5
