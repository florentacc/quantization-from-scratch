"""A small version of GPTQ (Frantar et al., 2022), in NumPy.

Rounding each weight to its nearest level (RTN) minimises the error on the
weights. What we actually care about is the error on the *output* of the layer

    || X W^T - X W_hat^T ||^2     X: (n_samples, in), W: (out, in)

The two differ as soon as the inputs are correlated. GPTQ quantizes the
columns of W one after the other and, after each column, moves the columns
that are still in full precision so that they absorb the error just made.

The update comes from Optimal Brain Surgeon. With H = X^T X, quantizing
column j with error e_j = w_j - q_j is best compensated by

    w_k  <-  w_k - e_j * [H^-1]_jk / [H^-1]_jj          for all k > j

and H^-1 must then be restricted to the remaining columns. Doing this for
every j is exactly a Cholesky factorisation of H^-1, so we compute the upper
factor U (H^-1 = U^T U) once and read row j of U at step j.

Not implemented compared with the paper: lazy block updates (a speed
optimisation) and the choice of the column order.
"""

import numpy as np

from .granularity import expand_scales, group_scales


def hessian(x: np.ndarray) -> np.ndarray:
    """H = X^T X / n for layer inputs X of shape (n_samples, in_features)."""
    x = np.asarray(x, dtype=np.float64)
    return x.T @ x / x.shape[0]


def gptq_quantize(w, h, bits, group_size=None, clip="absmax", damp=0.01):
    """Quantize w (out, in) using the input Hessian h (in, in).

    Returns the dequantized matrix (float32), like `fake_quantize`.
    The scales are computed once from the original weights, so RTN and GPTQ
    use the same grid and only differ by which grid point they pick.
    """
    w = np.array(w, dtype=np.float64)               # working copy
    h = np.array(h, dtype=np.float64)
    cols = w.shape[1]
    qmax = 2 ** (bits - 1) - 1
    s = expand_scales(group_scales(w, bits, group_size, clip), cols)

    # an input that is always zero gives a zero row/column in H: its weight
    # has no effect on the output, so we can freeze it
    dead = np.diag(h) == 0
    h[dead, dead] = 1.0
    w[:, dead] = 0.0

    # damping keeps H well conditioned (few samples -> H is close to singular)
    h += damp * np.mean(np.diag(h)) * np.eye(cols)

    u = np.linalg.cholesky(np.linalg.inv(h)).T      # upper, H^-1 = U^T U

    w_hat = np.zeros_like(w)
    for j in range(cols):
        col = w[:, j]
        q = np.clip(np.round(col / s[:, j]), -qmax, qmax) * s[:, j]
        w_hat[:, j] = q
        err = (col - q) / u[j, j]
        w[:, j + 1:] -= np.outer(err, u[j, j + 1:])
    return w_hat.astype(np.float32)


def output_error(w, w_hat, x) -> float:
    """Relative output error ||X (W - W_hat)^T||^2 / ||X W^T||^2."""
    x = np.asarray(x, dtype=np.float64)
    ref = x @ np.asarray(w, dtype=np.float64).T
    out = x @ np.asarray(w_hat, dtype=np.float64).T
    return float(((ref - out) ** 2).sum() / (ref**2).sum())
