"""Experiment 3: round-to-nearest against GPTQ on one linear layer.

Run from anywhere:  python experiments/03_gptq.py

The layer is y = W x with correlated inputs. Both methods use the same
per-channel absmax grid; the error is measured on inputs that were NOT used
to build the Hessian.
"""

import _common
import matplotlib.pyplot as plt
import numpy as np

from quant import fake_quantize, gptq_quantize, hessian, mse, output_error

rng = np.random.default_rng(42)
D_IN, D_OUT = 256, 64


def ar1_inputs(n, rho):
    """Inputs whose neighbouring features have correlation rho (AR(1))."""
    x = np.empty((n, D_IN))
    x[:, 0] = rng.normal(size=n)
    for k in range(1, D_IN):
        x[:, k] = rho * x[:, k - 1] + np.sqrt(1 - rho**2) * rng.normal(size=n)
    return x


w = rng.normal(size=(D_OUT, D_IN))

# ---------------------------------------------------------------- bits
x_cal, x_test = ar1_inputs(4096, 0.9), ar1_inputs(4096, 0.9)
h = hessian(x_cal)
print("Relative output error on held-out inputs, correlation 0.9, 4096 calibration samples")
print(f"{'bits':>5} {'RTN':>11} {'GPTQ':>11} {'ratio':>7} {'weight MSE RTN':>15} {'weight MSE GPTQ':>16}")
BITS = list(range(2, 9))
e_rtn, e_gptq = [], []
for bits in BITS:
    w_rtn = fake_quantize(w, bits)
    w_gptq = gptq_quantize(w, h, bits)
    e_rtn.append(output_error(w, w_rtn, x_test))
    e_gptq.append(output_error(w, w_gptq, x_test))
    print(f"{bits:>5} {e_rtn[-1]:>11.3e} {e_gptq[-1]:>11.3e} {e_rtn[-1] / e_gptq[-1]:>7.2f} "
          f"{mse(w, w_rtn):>15.3e} {mse(w, w_gptq):>16.3e}")

fig, ax = plt.subplots()
ax.plot(BITS, e_rtn, "o-", label="round to nearest")
ax.plot(BITS, e_gptq, "o-", label="GPTQ")
ax.set_yscale("log")
ax.set_xlabel("bits")
ax.set_ylabel("relative output error")
ax.set_title("One linear layer, correlated inputs (rho = 0.9)")
ax.legend()
_common.save(fig, "03_gptq_vs_rtn.png")

# --------------------------------------------------------- correlation
print("\nEffect of the input correlation (4 bits, 4096 calibration samples)")
print(f"{'rho':>6} {'RTN':>11} {'GPTQ':>11} {'ratio':>7}")
for rho in (0.0, 0.5, 0.9, 0.99):
    xc, xt = ar1_inputs(4096, rho), ar1_inputs(4096, rho)
    a = output_error(w, fake_quantize(w, 4), xt)
    b = output_error(w, gptq_quantize(w, hessian(xc), 4), xt)
    print(f"{rho:>6} {a:>11.3e} {b:>11.3e} {a / b:>7.2f}")

# ------------------------------------------------- calibration set size
print("\nEffect of the number of calibration samples (4 bits, rho = 0.9, 256 inputs)")
print(f"{'samples':>8} {'RTN':>11} {'GPTQ':>11} {'ratio':>7}")
a = output_error(w, fake_quantize(w, 4), x_test)
for n in (32, 128, 256, 1024, 4096):
    b = output_error(w, gptq_quantize(w, hessian(x_cal[:n]), 4), x_test)
    print(f"{n:>8} {a:>11.3e} {b:>11.3e} {a / b:>7.2f}")
