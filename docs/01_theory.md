# Step 1: rounding error of uniform quantization

All numbers below come from `experiments/01_rounding_error.py` (seed 42,
N = 1,000,000 values per run, symmetric absmax quantization).

## Setup

For `b` bits the symmetric scheme uses the integer codes `-qmax .. qmax`,
with `qmax = 2^(b-1) - 1` (so 127 for int8, 7 for int4; the code `-2^(b-1)` is
left unused to keep the grid symmetric). With

    scale = max|x| / qmax,    q = round(x / scale),    x_hat = scale * q

the step between two neighbouring levels is `scale`. I write `Δ = scale`.

## 1. Where Δ²/12 comes from

Because the scale comes from the absmax, nothing is ever clipped, so the
error `e = x - x_hat` always lies in `[-Δ/2, Δ/2]`. If the values are spread
smoothly over many steps, `e` is close to uniform on that interval, and

    E[e²] = (1/Δ) ∫ from -Δ/2 to Δ/2 of e² de = Δ² / 12.

Measured / predicted MSE:

| bits | uniform data | gaussian data |
|------|--------------|---------------|
| 2    | 0.999        | 0.447         |
| 3    | 1.000        | 0.999         |
| 4    | 0.999        | 1.000         |
| 8    | 1.000        | 1.000         |

The model is accurate from 3 bits on. It fails for Gaussian data at 2 bits:
there are only three levels (-1, 0, 1) with a step of 5.1 while the standard
deviation is 1, so almost every value falls into the "0" bucket and the error
is not uniform at all. The assumption "the density is flat across one step"
is what breaks, not the formula.

## 2. SQNR and "6 dB per bit"

With `SQNR = 10 log10(E[x²] / MSE)`, uniform data on [-1, 1] gives
`E[x²] = 1/3` and `MSE = 1 / (12 qmax²)`, so

    SQNR = 10 log10(4 qmax²) = 20 log10(2 qmax).

Each extra bit roughly doubles `qmax`, which adds `20 log10(2) = 6.02 dB`.
The measured slope between 4 and 8 bits is 6.28 dB per bit, a bit more than
6.02, because `qmax = 2^(b-1) - 1` is not exactly a power of two:
`20 log10(127 / 7) / 4 = 6.29`. The slope tends to 6.02 as `b` grows.

For Gaussian data the same computation gives

    SQNR = 10 log10(12 qmax² σ² / absmax²),

so the SQNR is lower than for uniform data by `20 log10(absmax / σ)` plus a
constant. At 8 bits: 38.7 dB (Gaussian) against 48.1 dB (uniform).

## 3. The absmax depends on how many values you quantize

For Gaussian data `max|x|` grows slowly with the number of samples (roughly
like `σ sqrt(2 ln N)`), so a bigger tensor gets a coarser grid:

| N          | max abs | scale  | SQNR at 8 bits |
|------------|---------|--------|----------------|
| 100        | 2.98    | 0.0235 | 43.0 dB        |
| 10,000     | 4.41    | 0.0347 | 40.1 dB        |
| 1,000,000  | 5.22    | 0.0411 | 38.5 dB        |
| 10,000,000 | 5.20    | 0.0409 | 38.6 dB        |

The effect is small here, but it motivates quantizing small groups of values
with their own scale instead of a whole tensor (step 2).

## 4. One outlier ruins a per-tensor scale

Same Gaussian data, but with one value replaced by 100:

| bits | SQNR (no outlier) | SQNR (one outlier) |
|------|-------------------|--------------------|
| 4    | 13.6 dB           | 0.04 dB            |
| 6    | 26.5 dB           | 1.5 dB             |
| 8    | 38.7 dB           | 12.9 dB            |

At 4 bits the step is 14.3, so every "normal" value (|x| < 7) is rounded to 0.
The MSE is 0.9989, essentially the variance of the data: the whole tensor was
replaced by zeros except the outlier. Even at 8 bits the outlier costs about
26 dB. Large language models are known to have a few such outlier channels in
their activations, which is the reason 8-bit schemes are less trivial than
they look.

## 5. Memory

A 4096 x 4096 weight matrix (scales ignored):

| format                              | size    |
|-------------------------------------|---------|
| float32                             | 64 MiB  |
| float16                             | 32 MiB  |
| int8                                | 16 MiB  |
| int4 stored in an int8 array        | 16 MiB  |
| int4 packed (2 values per byte)     | 8 MiB   |

Packing matters: NumPy (like most frameworks) has no int4 dtype, so without
`pack_int4` an "int4" tensor takes as much room as int8.

Back-of-the-envelope for a 7-billion-parameter model, weights only:
fp16 = 7e9 x 2 bytes = 14 GB, int8 = 7 GB, int4 = 3.5 GB. The KV cache, the
activations and the runtime come on top, and are covered in the report (section 8).

## Things to try on your own

- Check the 6.28 dB figure by changing `qmax` to `2^(b-1)` and see how the slope moves.
- Compare symmetric and asymmetric quantization on post-ReLU data (the unit
  test only checks the direction of the effect, not its size).
- Replace the Gaussian by a heavier-tailed distribution (Student-t) and
  see how the SQNR changes.
