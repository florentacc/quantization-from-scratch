"""Experiment 5: where does the RAM go?

Run from anywhere:  python experiments/05_memory.py

  A. Weights and KV cache of two 7-8 billion parameter models (formulas).
  B. A real 4-bit file: pack the tiny GPT, compare the file size with the
     formula, reload it and check that the loss is unchanged.
"""

import copy
import os

import _common
import matplotlib.pyplot as plt
import numpy as np
import torch

from lm.data import load_splits
from lm.model import load
from lm.quantize import evaluate, linear_layers, quantize_rtn
from quant import bits_per_weight, dequantize_weight, pack_int4, quantize_weight, unpack_int4
from quant.memory import GB, ModelShape, kv_cache_bytes, weight_bytes

# ------------------------------------------------------------------ A
# Published shapes of two open models.
llama2 = ModelShape("Llama-2-7B", n_params=6.74e9, n_layer=32, d_model=4096, n_head=32)
llama3 = ModelShape("Llama-3-8B", n_params=8.03e9, n_layer=32, d_model=4096, n_head=32, n_kv_head=8)

formats = {
    "float32": 32,
    "float16": 16,
    "int8": 8,
    "int4, groups of 32": bits_per_weight(4096, 4, 32),
    "int4, per-channel": bits_per_weight(4096, 4),
}
print(f"A. Weights of {llama2.name} ({llama2.n_params / 1e9:.2f} billion parameters)")
print(f"{'format':<22} {'bits/weight':>12} {'GB':>7}")
for name, bpw in formats.items():
    print(f"{name:<22} {bpw:>12.3f} {weight_bytes(llama2.n_params, bpw) / GB:>7.2f}")

print("\nKV cache in float16 (GB), one sequence")
contexts = [512, 2048, 4096, 8192, 32768]
print(f"{'model':<12} {'per token':>10}" + "".join(f"{c:>8}" for c in contexts))
for shape in (llama2, llama3):
    per_token = kv_cache_bytes(shape, 1)
    print(f"{shape.name:<12} {per_token / 1e3:>7.0f} kB" + "".join(f"{kv_cache_bytes(shape, c) / GB:>8.2f}" for c in contexts))

ctx = 4096
fig, ax = plt.subplots()
names = list(formats)
weights = [weight_bytes(llama2.n_params, formats[n]) / GB for n in names]
cache = kv_cache_bytes(llama2, ctx) / GB
ax.bar(names, weights, label="weights")
ax.bar(names, [cache] * len(names), bottom=weights, label=f"KV cache, {ctx} tokens (float16)")
ax.set_ylabel("GB")
ax.set_title(f"{llama2.name}: memory by weight format")
ax.tick_params(axis="x", labelsize=7)
ax.legend()
_common.save(fig, "05_memory_7b.png")

# ------------------------------------------------------------------ B
model, _ = load("checkpoints/tiny_gpt.pt")
_, val_ids, _ = load_splits()
GROUP = 32

arrays, n_linear, n_scales = {}, 0, 0
for name, layer in linear_layers(model):
    w = layer.weight.detach().numpy()
    q, scales = quantize_weight(w, 4, GROUP, "mse")
    arrays[name + ".codes"] = pack_int4(q)
    arrays[name + ".scales"] = scales.astype(np.float16)
    n_linear += w.size
    n_scales += scales.size
other = {k: v.numpy() for k, v in model.state_dict().items()
         if not any(k == n + ".weight" for n, _ in linear_layers(model))}
n_other = sum(v.size for v in other.values())

os.makedirs("results", exist_ok=True)
path_q, path_f = "results/tiny_gpt_int4.npz", "results/tiny_gpt_float32.npz"
np.savez(path_q, **arrays, **other)
np.savez(path_f, **{k: v.numpy() for k, v in model.state_dict().items()})

predicted = n_linear * 4 / 8 + n_scales * 2 + n_other * 4
print(f"\nB. Tiny GPT: {n_linear:,} linear weights, {n_scales:,} scales, {n_other:,} other parameters")
print(f"float32 file:             {os.path.getsize(path_f):>9,} bytes")
print(f"int4 file (groups of {GROUP}): {os.path.getsize(path_q):>9,} bytes")
print(f"formula for the int4 file:{predicted:>10,.0f} bytes  (the rest is the .npz header)")
print(f"linear layers alone: {bits_per_weight(128, 4, GROUP):.2f} bits per weight")

# reload from the packed file only, and check the loss
stored = np.load(path_q)
reloaded = copy.deepcopy(model)
for name, layer in linear_layers(reloaded):
    shape = layer.weight.shape
    q = unpack_int4(stored[name + ".codes"], shape[0] * shape[1]).reshape(shape)
    w_hat = dequantize_weight(q, stored[name + ".scales"].astype(np.float64))
    layer.weight.data = torch.from_numpy(w_hat)

ref = quantize_rtn(copy.deepcopy(model), 4, GROUP, "mse")
print(f"\nloss float32:                    {evaluate(model, val_ids):.4f}")
print(f"loss int4, computed in memory:   {evaluate(ref, val_ids):.4f}")
print(f"loss int4, reloaded from file:   {evaluate(reloaded, val_ids):.4f}  (scales rounded to float16)")
