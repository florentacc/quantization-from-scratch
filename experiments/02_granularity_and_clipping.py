"""Experiment 2: where to put the scales, and whether to clip.

Run from anywhere:  python experiments/02_granularity_and_clipping.py

  A. Clipping a Gaussian: rounding noise against clipping noise.
  B. A matrix whose rows have different ranges: per-tensor, per-channel
     and per-group scales, with and without the MSE clip search.
"""

import math

import _common
import matplotlib.pyplot as plt
import numpy as np

from quant import bits_per_weight, fake_quantize, mse, quantize_symmetric, sqnr_db

rng = np.random.default_rng(42)

# ------------------------------------------------------------------ A
# x ~ N(0, 1), symmetric quantizer that saturates at +-c.


def quantize_with_threshold(x, bits, c):
    qmax = 2 ** (bits - 1) - 1
    step = c / qmax
    return np.clip(np.round(x / step), -qmax, qmax) * step


def model_mse(bits, c):
    """Rounding noise inside [-c, c] plus clipping noise outside."""
    qmax = 2 ** (bits - 1) - 1
    tail = 0.5 * math.erfc(c / math.sqrt(2))                 # P(x > c)
    pdf = math.exp(-c * c / 2) / math.sqrt(2 * math.pi)
    rounding = (c / qmax) ** 2 / 12 * (1 - 2 * tail)
    clipping = 2 * ((1 + c * c) * tail - c * pdf)            # E[(|x| - c)^2 ; |x| > c]
    return rounding, clipping


x = rng.normal(size=1_000_000)
absmax = float(np.abs(x).max())
thresholds = np.linspace(0.5, 6.0, 111)

print("A. Gaussian data, saturation threshold c (in standard deviations)")
print(f"   absmax of the sample: {absmax:.2f}\n")
print(f"{'bits':>5} {'best c':>7} {'model c':>8} {'SQNR best':>10} {'SQNR absmax':>12} {'gain dB':>8}")
fig, ax = plt.subplots()
for bits in range(2, 9):
    measured = np.array([mse(x, quantize_with_threshold(x, bits, c)) for c in thresholds])
    model = np.array([sum(model_mse(bits, c)) for c in thresholds])
    c_best = thresholds[measured.argmin()]
    snr_best = -10 * np.log10(measured.min() / np.mean(x**2))
    snr_absmax = sqnr_db(x, quantize_symmetric(x, bits).dequantize())
    print(f"{bits:>5} {c_best:>7.2f} {thresholds[model.argmin()]:>8.2f} {snr_best:>10.2f} "
          f"{snr_absmax:>12.2f} {snr_best - snr_absmax:>8.2f}")
    if bits in (3, 4, 6):
        (line,) = ax.plot(thresholds, measured, label=f"{bits} bits, measured")
        ax.plot(thresholds, model, "--", color=line.get_color(), label=f"{bits} bits, model")
ax.axvline(absmax, color="gray", ls=":", label="absmax")
ax.set_yscale("log")
ax.set_xlabel("saturation threshold c (standard deviations)")
ax.set_ylabel("MSE")
ax.set_title("Clipping a Gaussian: rounding noise vs clipping noise")
ax.legend()
_common.save(fig, "02_clipping_tradeoff.png")

# the two noise terms at 4 bits
r4 = [model_mse(4, c) for c in thresholds]
fig, ax = plt.subplots()
ax.plot(thresholds, [r[0] for r in r4], label="rounding noise")
ax.plot(thresholds, [r[1] for r in r4], label="clipping noise")
ax.plot(thresholds, [sum(r) for r in r4], "k--", label="sum")
ax.set_yscale("log")
ax.set_ylim(1e-5, 1)
ax.set_xlabel("saturation threshold c (standard deviations)")
ax.set_ylabel("MSE (model)")
ax.set_title("The two error terms at 4 bits")
ax.legend()
_common.save(fig, "02_two_noise_terms.png")

# ------------------------------------------------------------------ B
rows, cols = 256, 1024
w = rng.normal(size=(rows, cols)) * np.exp(rng.normal(0, 1.0, size=(rows, 1)))
outliers = rng.random(w.shape) < 0.001                       # 0.1 % of the weights
w[outliers] *= 10

configs = {
    "per-tensor, absmax": None,
    "per-channel, absmax": dict(group_size=None, clip="absmax"),
    "per-channel, MSE clip": dict(group_size=None, clip="mse"),
    "groups of 32, absmax": dict(group_size=32, clip="absmax"),
    "groups of 32, MSE clip": dict(group_size=32, clip="mse"),
}
BITS = list(range(2, 9))
table = {}
for name, cfg in configs.items():
    table[name] = []
    for bits in BITS:
        w_hat = quantize_symmetric(w, bits).dequantize() if cfg is None else fake_quantize(w, bits, **cfg)
        table[name].append(sqnr_db(w, w_hat))

print(f"\nB. {rows}x{cols} matrix, log-normal row ranges, 0.1 % outliers (x10). SQNR in dB")
print(f"{'method':<24}" + "".join(f"{b:>7}" for b in BITS))
for name, snr in table.items():
    print(f"{name:<24}" + "".join(f"{s:>7.1f}" for s in snr))

fig, ax = plt.subplots()
for name, snr in table.items():
    ax.plot(BITS, snr, "o-", label=name)
ax.set_xlabel("bits")
ax.set_ylabel("SQNR (dB)")
ax.set_title("Granularity of the scales (synthetic matrix)")
ax.legend()
_common.save(fig, "02_granularity.png")

print("\nGroup size at 4 bits (MSE clip): accuracy against storage (16-bit scales)")
print(f"{'group size':>11} {'bits/weight':>12} {'SQNR dB':>9}")
for g in (1024, 256, 128, 64, 32, 16, 8):
    snr = sqnr_db(w, fake_quantize(w, 4, group_size=g, clip="mse"))
    print(f"{g:>11} {bits_per_weight(cols, 4, g):>12.3f} {snr:>9.2f}")
snr5 = sqnr_db(w, fake_quantize(w, 5, clip="mse"))
print(f"{'5 bits, per-channel':>24} -> {bits_per_weight(cols, 5):.3f} bits/weight, {snr5:.2f} dB")
