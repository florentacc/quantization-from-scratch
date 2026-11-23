"""Experiment 4: quantize a real (small) language model.

Run from anywhere, after `python -m lm.train`:

    python experiments/04_language_model.py

Metric: validation loss in nats per character, and perplexity = exp(loss).
"""

import copy

import _common
import matplotlib.pyplot as plt
import numpy as np
import torch

from lm.data import load_splits
from lm.model import load
from lm.quantize import evaluate, linear_layers, quantize_gptq, quantize_rtn

torch.manual_seed(0)
rng = np.random.default_rng(0)

model, chars = load("checkpoints/tiny_gpt.pt")
train_ids, val_ids, _ = load_splits()
block = model.cfg.block_size

# calibration data for GPTQ: 128 windows taken from the TRAINING split
starts = rng.integers(0, len(train_ids) - block, size=128)
calib = torch.from_numpy(np.stack([train_ids[s:s + block] for s in starts]))

n_linear = sum(m.weight.numel() for _, m in linear_layers(model))
n_total = sum(p.numel() for p in model.parameters())
base = evaluate(model, val_ids)
print(f"{n_total:,} parameters, {n_linear:,} of them in linear layers ({100 * n_linear / n_total:.1f} %)")
print(f"float32 baseline: loss {base:.4f} nats/char, perplexity {np.exp(base):.3f}\n")

methods = {
    "per-tensor, absmax": lambda m, b: quantize_rtn(m, b, per_tensor=True),
    "per-channel, absmax": lambda m, b: quantize_rtn(m, b),
    "per-channel, MSE clip": lambda m, b: quantize_rtn(m, b, clip="mse"),
    "groups of 32, MSE clip": lambda m, b: quantize_rtn(m, b, group_size=32, clip="mse"),
    "GPTQ, per-channel, MSE clip": lambda m, b: quantize_gptq(m, calib, b, clip="mse"),
    "GPTQ, groups of 32, MSE clip": lambda m, b: quantize_gptq(m, calib, b, group_size=32, clip="mse"),
}
BITS = [2, 3, 4, 5, 6, 8]
loss = {name: [evaluate(fn(copy.deepcopy(model), b), val_ids) for b in BITS] for name, fn in methods.items()}

print("Validation loss (nats per character)")
print(f"{'method':<30}" + "".join(f"{b:>8}" for b in BITS))
for name, values in loss.items():
    print(f"{name:<30}" + "".join(f"{v:>8.4f}" for v in values))
print("\nPerplexity")
print(f"{'method':<30}" + "".join(f"{b:>8}" for b in BITS))
for name, values in loss.items():
    print(f"{name:<30}" + "".join(f"{np.exp(v):>8.2f}" for v in values))

fig, ax = plt.subplots()
FLOOR = 1e-3            # below this the difference is too small to mean anything
for name, values in loss.items():
    ax.plot(BITS, np.maximum(np.array(values) - base, FLOOR), "o-", label=name)
ax.axhline(FLOOR, color="gray", ls=":")
ax.text(2.05, FLOOR * 1.15, "differences below 0.001 are drawn here", fontsize=7, color="gray")
ax.set_yscale("log")
ax.set_xlabel("bits")
ax.set_ylabel("loss increase over float32 (nats/char)")
ax.set_title("Tiny GPT on Shakespeare: cost of quantization")
ax.legend()
_common.save(fig, "04_loss_vs_bits.png")

# ------------------------------------------------- which layers matter
print("\nSensitivity: quantize ONE kind of layer to 3 bits (per-channel, absmax)")
print(f"{'layers':<12} {'weights':>9} {'loss':>8} {'increase':>9}")
for kind in ("attn.qkv", "attn.proj", "mlp.fc", "mlp.proj", "head"):
    m = quantize_rtn(copy.deepcopy(model), 3, only=kind)
    n = sum(l.weight.numel() for name, l in linear_layers(model) if name.endswith(kind))
    v = evaluate(m, val_ids)
    print(f"{kind:<12} {n:>9,} {v:>8.4f} {v - base:>+9.4f}")

# ------------------------------------------------------------ samples
print("\nSamples (same seed, 200 characters)")
for label, m in [("float32", model),
                 ("4 bits, GPTQ groups of 32", quantize_gptq(copy.deepcopy(model), calib, 4, 32, "mse")),
                 ("2 bits, per-channel absmax", quantize_rtn(copy.deepcopy(model), 2))]:
    torch.manual_seed(1)
    out = m.generate(torch.zeros((1, 1), dtype=torch.long), 200)[0].tolist()
    print(f"\n--- {label} ---\n" + "".join(chars[i] for i in out).strip())
