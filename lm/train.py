"""Train the small GPT on Tiny Shakespeare (CPU, a few minutes).

    python -m lm.train            # writes checkpoints/tiny_gpt.pt
"""

import argparse
import os
import time

import numpy as np
import torch

from .data import ROOT, load_splits
from .model import Config, TinyGPT, save


def get_batch(ids, block_size, batch_size, rng):
    start = rng.integers(0, len(ids) - block_size - 1, size=batch_size)
    x = np.stack([ids[s:s + block_size] for s in start])
    y = np.stack([ids[s + 1:s + block_size + 1] for s in start])
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def estimate_loss(model, ids, rng, n_batches=20, batch_size=64):
    model.eval()
    losses = [model(*get_batch(ids, model.cfg.block_size, batch_size, rng)).item() for _ in range(n_batches)]
    model.train()
    return float(np.mean(losses))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train_ids, val_ids, chars = load_splits()
    model = TinyGPT(Config(vocab_size=len(chars)))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{n_params:,} parameters, {len(train_ids):,} training characters")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        x, y = get_batch(train_ids, model.cfg.block_size, args.batch_size, rng)
        loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == 1:
            print(f"step {step:>5}  train {estimate_loss(model, train_ids, rng):.3f}  "
                  f"val {estimate_loss(model, val_ids, rng):.3f}  ({time.time() - t0:.0f} s)")

    path = os.path.join(ROOT, "checkpoints", "tiny_gpt.pt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save(model, chars, path)
    print(f"saved {path}")

    model.eval()
    sample = model.generate(torch.zeros((1, 1), dtype=torch.long), 300)[0].tolist()
    print("\n--- sample ---\n" + "".join(chars[i] for i in sample))


if __name__ == "__main__":
    main()
