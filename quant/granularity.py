"""Quantization of a 2-D weight matrix with one scale per row or per group.

A weight matrix has shape (rows, cols) = (out_features, in_features).

* per-channel: one scale for each row (each output neuron);
* per-group:   each row is cut into groups of `group_size` consecutive
               weights, and every group gets its own scale.

Smaller groups follow the local range of the weights more closely, but each
scale has to be stored too, so the real cost is a little above `bits` per
weight (see `bits_per_weight`).

Only the symmetric scheme is used here: weights are roughly centred on zero.
"""

import numpy as np

# clip ratios tried by the MSE search (1.0 = plain absmax, no clipping)
CLIP_GRID = np.linspace(0.30, 1.00, 36)


def _as_groups(w: np.ndarray, group_size: "int | None") -> np.ndarray:
    """View w as (rows, n_groups, group_size)."""
    rows, cols = w.shape
    if group_size is None:
        group_size = cols
    if cols % group_size:
        raise ValueError(f"group_size {group_size} does not divide {cols} columns")
    return w.reshape(rows, cols // group_size, group_size)


def group_scales(w, bits, group_size=None, clip="absmax") -> np.ndarray:
    """Scale of every group, shape (rows, n_groups).

    clip="absmax": scale = max|w| / qmax, nothing is clipped.
    clip="mse":    try several clipping thresholds below the absmax and keep,
                   for each group, the one with the smallest squared error.
    """
    if clip not in ("absmax", "mse"):
        raise ValueError("clip must be 'absmax' or 'mse'")
    g = _as_groups(np.asarray(w, dtype=np.float64), group_size)
    qmax = 2 ** (bits - 1) - 1
    absmax = np.abs(g).max(axis=-1)
    absmax = np.where(absmax > 0, absmax, 1.0)      # all-zero group
    if clip == "absmax":
        return absmax / qmax

    best_scale = absmax / qmax
    best_err = np.full(absmax.shape, np.inf)
    for ratio in CLIP_GRID:
        scale = ratio * absmax / qmax
        s = scale[..., None]
        err = ((g - np.clip(np.round(g / s), -qmax, qmax) * s) ** 2).sum(axis=-1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_scale = np.where(better, scale, best_scale)
    return best_scale


def expand_scales(scales: np.ndarray, cols: int) -> np.ndarray:
    """Repeat group scales so that there is one value per weight: (rows, cols)."""
    rows, n_groups = scales.shape
    return np.repeat(scales, cols // n_groups, axis=1)


def quantize_weight(w, bits, group_size=None, clip="absmax"):
    """Return (codes, scales). codes is int8 with the shape of w."""
    w = np.asarray(w, dtype=np.float64)
    qmax = 2 ** (bits - 1) - 1
    scales = group_scales(w, bits, group_size, clip)
    s = expand_scales(scales, w.shape[1])
    q = np.clip(np.round(w / s), -qmax, qmax).astype(np.int8)
    return q, scales


def dequantize_weight(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return (q * expand_scales(scales, q.shape[1])).astype(np.float32)


def fake_quantize(w, bits, group_size=None, clip="absmax") -> np.ndarray:
    """Quantize then dequantize: the matrix the model really computes with."""
    return dequantize_weight(*quantize_weight(w, bits, group_size, clip))


def bits_per_weight(cols: int, bits: int, group_size=None, scale_bits: int = 16) -> float:
    """Average storage cost per weight once the scales are counted."""
    if group_size is None:
        group_size = cols
    return bits + scale_bits / group_size
