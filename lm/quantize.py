"""Apply the NumPy quantizers of `quant/` to the linear layers of the model.

Only the nn.Linear weights are quantized. Embeddings and LayerNorm
parameters stay in float32 (they are a small share of the parameters).
"""

import numpy as np
import torch
import torch.nn as nn

from quant import fake_quantize, gptq_quantize, quantize_symmetric


def linear_layers(model):
    """(name, module) for every nn.Linear, in the order of the forward pass."""
    return [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]


def _set_weight(layer, w_hat):
    layer.weight.data = torch.from_numpy(np.ascontiguousarray(w_hat)).to(layer.weight.dtype)


def quantize_rtn(model, bits, group_size=None, clip="absmax", per_tensor=False, only=None):
    """Round to nearest, layer by layer. `only` restricts to names ending with it."""
    for name, layer in linear_layers(model):
        if only is not None and not name.endswith(only):
            continue
        w = layer.weight.detach().numpy()
        if per_tensor:
            w_hat = quantize_symmetric(w, bits).dequantize()
        else:
            w_hat = fake_quantize(w, bits, group_size, clip)
        _set_weight(layer, w_hat)
    return model


@torch.no_grad()
def quantize_gptq(model, calib, bits, group_size=None, clip="absmax"):
    """GPTQ, sequentially: each layer sees the inputs produced by the layers
    already quantized before it, as it will at inference time.

    calib: LongTensor (n_sequences, block_size) of token ids.
    """
    for _, layer in linear_layers(model):
        d_in = layer.weight.shape[1]
        h = np.zeros((d_in, d_in))
        n = 0

        def hook(_module, inputs):
            nonlocal h, n
            x = inputs[0].reshape(-1, d_in).double().numpy()
            h += x.T @ x
            n += x.shape[0]

        handle = layer.register_forward_pre_hook(hook)
        for batch in calib.split(32):
            model(batch)
        handle.remove()
        w_hat = gptq_quantize(layer.weight.numpy(), h / n, bits, group_size, clip)
        _set_weight(layer, w_hat)
    return model


@torch.no_grad()
def evaluate(model, ids, batch_size=128):
    """Mean cross-entropy (nats per character) over non-overlapping windows."""
    block = model.cfg.block_size
    n = (len(ids) - 1) // block
    x = torch.from_numpy(ids[: n * block].reshape(n, block))
    y = torch.from_numpy(ids[1: n * block + 1].reshape(n, block))
    total = 0.0
    for xb, yb in zip(x.split(batch_size), y.split(batch_size)):
        total += model(xb, yb).item() * xb.shape[0]
    return total / n
