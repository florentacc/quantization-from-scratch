# quantization-from-scratch

Why does a 4-bit model need four times less memory than the 16-bit one, what
does it cost in accuracy, and where does it break?

This repository rebuilds weight quantization step by step in NumPy, checks
every formula with an experiment, then applies it to a small GPT trained on
Shakespeare.

**Full write-up with the derivations: [report/report.pdf](report/report.pdf)**

## Results in short

| | |
|---|---|
| Rounding noise | matches `step^2 / 12` from 3 bits on; about 6 dB of SQNR per bit |
| One outlier among 1e6 values | per-tensor 4-bit SQNR drops from 13.6 dB to 0.04 dB |
| Clipping a Gaussian at 4 bits | best threshold 2.5 sigma, +5.2 dB over absmax |
| GPTQ on one layer (correlated inputs) | output error divided by about 5 at every bit width |
| Tiny GPT, 8 bits | no measurable loss with any method |
| Tiny GPT, 4 bits | loss +0.097 (naive) down to +0.009 (GPTQ, groups of 32) |
| Tiny GPT, 2 bits | broken with every post-training method tried |
| 4-bit file of the tiny GPT | 5.8x smaller than float32 (4.5 bits per weight with the scales) |

Validation loss of the tiny GPT (float32: 1.612 nats per character):

| method | 2 bits | 3 bits | 4 bits | 8 bits |
|---|---|---|---|---|
| per-tensor, absmax | 4.602 | 2.193 | 1.709 | 1.612 |
| per-channel, absmax | 3.657 | 1.819 | 1.644 | 1.612 |
| per-channel, MSE clip | 2.519 | 1.741 | 1.636 | 1.612 |
| groups of 32, MSE clip | 2.479 | 1.711 | 1.628 | 1.612 |
| GPTQ, groups of 32, MSE clip | 2.284 | 1.663 | 1.621 | 1.612 |

![loss increase against bits](results/04_loss_vs_bits.png)

## Steps

1. **Uniform quantization** - symmetric and asymmetric schemes, int4 packing,
   the rounding-noise model (`quant/basics.py`, `quant/packing.py`)
2. **Scales and clipping** - per-channel and per-group scales, MSE-optimal
   clipping (`quant/granularity.py`)
3. **GPTQ** - error-compensating rounding from the input Hessian (`quant/gptq.py`)
4. **A real model** - a 0.8M-parameter GPT, loss against bits for each method (`lm/`)
5. **Memory** - weights, KV cache, and a real packed 4-bit file (`quant/memory.py`)

## Run it

    pip install -r requirements.txt
    pytest

    python experiments/01_rounding_error.py
    python experiments/02_granularity_and_clipping.py
    python experiments/03_gptq.py
    python experiments/04_language_model.py      # about 2 minutes on CPU
    python experiments/05_memory.py

The trained model is in `checkpoints/tiny_gpt.pt`, so experiments 4 and 5 run
directly. To retrain it (about 10 minutes on a laptop CPU; the text is
downloaded on first use):

    python -m lm.train

Retraining gives slightly different weights from one machine to another, so
the numbers of experiments 4 and 5 will move a little. The numbers in the
report correspond to the checkpoint in this repository; the text output of
each experiment is saved in `results/*_output.txt`.

## Layout

    quant/          NumPy quantizers (no PyTorch needed)
    lm/             small GPT, training script, glue between PyTorch and quant/
    experiments/    one script per step, writes figures and tables to results/
    tests/          pytest
    report/         LaTeX source and PDF of the write-up
    docs/           notes for step 1

## Limits

Weights only (no activation quantization), no quantization-aware training, no
speed measurements, and a very small model: the ordering of the methods is
more trustworthy than the absolute numbers. Next step: run the same code on
GPT-2.

## References

- Frantar et al., *GPTQ*, arXiv:2210.17323
- Hassibi and Stork, *Optimal Brain Surgeon*, NeurIPS 1993
- Nagel et al., *A White Paper on Neural Network Quantization*, arXiv:2106.08295
- The model follows Karpathy's nanoGPT.
