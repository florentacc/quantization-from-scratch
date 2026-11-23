import numpy as np
import pytest

from quant import (
    mse,
    pack_int4,
    quantize_asymmetric,
    quantize_symmetric,
    unpack_int4,
)

RNG = np.random.default_rng(0)


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
def test_symmetric_error_is_at_most_half_a_step(bits):
    x = RNG.normal(size=10_000).astype(np.float32)
    qt = quantize_symmetric(x, bits)
    # absmax never clips, so the only error is rounding: |e| <= scale / 2
    assert np.max(np.abs(x - qt.dequantize())) <= qt.scale / 2 + 1e-6


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
def test_asymmetric_error_is_at_most_half_a_step(bits):
    x = RNG.uniform(-1.0, 3.0, size=10_000).astype(np.float32)
    qt = quantize_asymmetric(x, bits)
    assert np.max(np.abs(x - qt.dequantize())) <= qt.scale / 2 + 1e-6


def test_symmetric_codes_stay_in_range():
    qt = quantize_symmetric(RNG.normal(size=1000) * 50, bits=4)
    assert qt.q.min() >= -7 and qt.q.max() <= 7      # we never use -8


def test_asymmetric_codes_stay_in_range():
    qt = quantize_asymmetric(RNG.normal(size=1000) + 5, bits=4)
    assert qt.q.min() >= 0 and qt.q.max() <= 15


def test_zero_is_represented_exactly():
    x = np.array([-0.3, 0.0, 1.7, 2.9], dtype=np.float32)
    for qt in (quantize_symmetric(x, 4), quantize_asymmetric(x, 4)):
        assert qt.dequantize()[1] == 0.0


def test_asymmetric_wins_on_one_sided_data():
    # post-ReLU-like data: the symmetric scheme wastes half of its codes
    x = np.abs(RNG.normal(size=100_000)).astype(np.float32)
    err_sym = mse(x, quantize_symmetric(x, 4).dequantize())
    err_asym = mse(x, quantize_asymmetric(x, 4).dequantize())
    assert err_asym < err_sym


def test_constant_and_zero_tensors_do_not_crash():
    for x in (np.zeros(10), np.full(10, 3.0)):
        quantize_symmetric(x, 8).dequantize()
        quantize_asymmetric(x, 8).dequantize()


def test_bits_out_of_range():
    with pytest.raises(ValueError):
        quantize_symmetric(np.ones(3), bits=1)
    with pytest.raises(ValueError):
        quantize_asymmetric(np.ones(3), bits=9)


def test_pack_unpack_all_values():
    q = np.arange(-8, 8, dtype=np.int8)
    assert np.array_equal(unpack_int4(pack_int4(q), q.size), q)


@pytest.mark.parametrize("n", [1, 2, 3, 7, 100, 1001])
def test_pack_unpack_random_lengths(n):
    q = RNG.integers(-8, 8, size=n).astype(np.int8)
    packed = pack_int4(q)
    assert packed.dtype == np.uint8
    assert packed.size == (n + 1) // 2
    assert np.array_equal(unpack_int4(packed, n), q)


def test_pack_rejects_values_that_do_not_fit():
    with pytest.raises(ValueError):
        pack_int4(np.array([8], dtype=np.int8))
    with pytest.raises(ValueError):
        pack_int4(np.array([-9], dtype=np.int8))


def test_pack_layout_is_low_nibble_first():
    # codes 1 and 2 -> byte 0x21 (high nibble = second element)
    assert pack_int4(np.array([1, 2], dtype=np.int8))[0] == 0x21
    # -1 is 0xF in two's complement on 4 bits
    assert pack_int4(np.array([-1, 0], dtype=np.int8))[0] == 0x0F
