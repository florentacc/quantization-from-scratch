"""Experiment 1: how big is the rounding error, and what does it depend on?

Run from the repository root:  python experiments/01_rounding_error.py

Questions:
  1. Is the measured MSE equal to scale^2 / 12 (the uniform-noise model)?
  2. Does the SQNR grow by about 6 dB per extra bit?
  3. What happens to a per-tensor scale when one value is an outlier?
  4. How much memory do the different formats really take?
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from quant import mse, pack_int4, quantize_symmetric, sqnr_db  # noqa: E402

rng = np.random.default_rng(42)
N = 1_000_000
BITS = list(range(2, 9))
os.makedirs("results", exist_ok=True)


def run(x, bits):
    """Quantize with absmax, return (scale, measured MSE, SQNR in dB)."""
    qt = quantize_symmetric(x, bits)
    x_hat = qt.dequantize()
    return qt.scale, mse(x, x_hat), sqnr_db(x, x_hat)


datasets = {
    "uniform [-1, 1]": rng.uniform(-1, 1, N),
    "gaussian N(0, 1)": rng.normal(0, 1, N),
}
gauss_outlier = rng.normal(0, 1, N)
gauss_outlier[0] = 100.0                       # a single outlier
datasets["gaussian + 1 outlier (100)"] = gauss_outlier

# ---------------------------------------------------------------- 1 and 2
print("Symmetric absmax quantization, N = 1,000,000 values\n")
results = {}
for name, x in datasets.items():
    results[name] = [run(x, b) for b in BITS]
    print(name)
    print(f"{'bits':>5} {'scale':>10} {'MSE measured':>14} {'scale^2/12':>12} {'ratio':>7} {'SQNR dB':>9}")
    for b, (scale, err, snr) in zip(BITS, results[name]):
        theory = scale**2 / 12
        print(f"{b:>5} {scale:>10.5f} {err:>14.3e} {theory:>12.3e} {err / theory:>7.3f} {snr:>9.2f}")
    print()

# slope of SQNR vs bits, fitted on 4..8 bits
for name in datasets:
    snr = np.array([r[2] for r in results[name]])
    slope = np.polyfit(BITS[2:], snr[2:], 1)[0]
    print(f"SQNR slope for '{name}' (4 to 8 bits): {slope:.2f} dB per bit")
print()

# figure 1: measured MSE versus the scale^2/12 prediction
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for name in list(datasets)[:2]:
    meas = [r[1] for r in results[name]]
    theo = [r[0] ** 2 / 12 for r in results[name]]
    (line,) = ax.plot(BITS, meas, "o-", label=f"{name}: measured")
    ax.plot(BITS, theo, "--", color=line.get_color(), label=f"{name}: scale$^2$/12")
ax.set_yscale("log")
ax.set_xlabel("bits")
ax.set_ylabel("MSE")
ax.set_title("Rounding error versus the uniform-noise model")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("results/01_mse_vs_model.png", dpi=150)

# figure 2: SQNR versus bits for the three datasets
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for name in datasets:
    ax.plot(BITS, [r[2] for r in results[name]], "o-", label=name)
ax.set_xlabel("bits")
ax.set_ylabel("SQNR (dB)")
ax.set_title("Signal-to-noise ratio of per-tensor absmax quantization")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("results/01_sqnr_vs_bits.png", dpi=150)

# ---------------------------------------------------------------- 3
print("Gaussian data, 8 bits: the absmax grows with the number of samples")
print(f"{'N':>10} {'max |x|':>9} {'scale':>9} {'SQNR dB':>9}")
for n in [100, 10_000, 1_000_000, 10_000_000]:
    x = rng.normal(0, 1, n)
    scale, _, snr = run(x, 8)
    print(f"{n:>10} {np.max(np.abs(x)):>9.2f} {scale:>9.4f} {snr:>9.2f}")
print()

# ---------------------------------------------------------------- 4
rows, cols = 4096, 4096
w = rng.normal(0, 0.02, (rows, cols)).astype(np.float32)
packed = pack_int4(quantize_symmetric(w, 4).q)
formats = {
    "float32": w.nbytes,
    "float16": w.size * 2,
    "int8": w.size,
    "int4, stored as int8 (no packing)": w.size,
    "int4, packed": packed.nbytes,
}
print(f"Memory of a {rows}x{cols} weight matrix (scale and zero-point ignored)")
for name, nbytes in formats.items():
    print(f"{name:<36} {nbytes / 2**20:>7.1f} MiB")
