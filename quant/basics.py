"""Uniform quantization of a tensor to n bits, written with plain NumPy.

Two schemes:

* symmetric (absmax): real values are mapped to the integers [-qmax, qmax],
  with qmax = 2**(bits-1) - 1. Zero maps to zero, there is no offset.
* asymmetric (zero-point): real values are mapped to [0, 2**bits - 1] with
  an integer offset (the zero-point), so the whole range [min, max] is used.

In both cases:  x ~ scale * (q - zero_point)
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class QuantizedTensor:
    q: np.ndarray          # integer codes (stored in an int8/uint8 container)
    scale: float
    zero_point: int        # always 0 for the symmetric scheme
    bits: int
    symmetric: bool

    def dequantize(self) -> np.ndarray:
        return (self.q.astype(np.float32) - self.zero_point) * self.scale


def _check_bits(bits: int) -> None:
    if not 2 <= bits <= 8:
        raise ValueError("bits must be between 2 and 8")


def quantize_symmetric(x: np.ndarray, bits: int = 8) -> QuantizedTensor:
    """absmax quantization: scale = max|x| / qmax."""
    _check_bits(bits)
    x = np.asarray(x, dtype=np.float32)
    qmax = 2 ** (bits - 1) - 1
    absmax = float(np.max(np.abs(x)))
    # a tensor full of zeros would give scale = 0 and a division by zero
    scale = absmax / qmax if absmax > 0 else 1.0
    q = np.clip(np.round(x / scale), -qmax, qmax).astype(np.int8)
    return QuantizedTensor(q, scale, 0, bits, symmetric=True)


def quantize_asymmetric(x: np.ndarray, bits: int = 8) -> QuantizedTensor:
    """min/max quantization with a zero-point, codes in [0, 2**bits - 1]."""
    _check_bits(bits)
    x = np.asarray(x, dtype=np.float32)
    levels = 2**bits - 1
    # the range must contain 0, otherwise 0.0 could not be represented exactly
    # (it matters for padding and for ReLU outputs)
    xmin = min(float(np.min(x)), 0.0)
    xmax = max(float(np.max(x)), 0.0)
    scale = (xmax - xmin) / levels if xmax > xmin else 1.0
    zero_point = int(np.clip(np.round(-xmin / scale), 0, levels))
    q = np.clip(np.round(x / scale) + zero_point, 0, levels).astype(np.uint8)
    return QuantizedTensor(q, scale, zero_point, bits, symmetric=False)


def mse(x: np.ndarray, x_hat: np.ndarray) -> float:
    return float(np.mean((np.asarray(x, np.float64) - np.asarray(x_hat, np.float64)) ** 2))


def sqnr_db(x: np.ndarray, x_hat: np.ndarray) -> float:
    """Signal-to-quantization-noise ratio in dB: 10 log10(E[x^2] / MSE)."""
    signal = float(np.mean(np.asarray(x, np.float64) ** 2))
    return 10.0 * np.log10(signal / mse(x, x_hat))
