import numpy as np

from quant import fake_quantize, gptq_quantize, hessian, output_error

RNG = np.random.default_rng(2)


def correlated_inputs(n=2000, d=48):
    mix = RNG.normal(size=(d, d)) * (0.9 ** np.arange(d))   # decaying spectrum
    return RNG.normal(size=(n, d)) @ mix.T


def test_identity_hessian_gives_rtn():
    # uncorrelated inputs: there is nothing to compensate, GPTQ must equal RTN
    w = RNG.normal(size=(16, 48))
    out = gptq_quantize(w, np.eye(48), bits=4, damp=0.0)
    assert np.allclose(out, fake_quantize(w, 4), atol=1e-6)


def test_gptq_beats_rtn_on_correlated_inputs():
    x = correlated_inputs()
    w = RNG.normal(size=(16, 48))
    for bits in (3, 4):
        e_rtn = output_error(w, fake_quantize(w, bits), x)
        e_gptq = output_error(w, gptq_quantize(w, hessian(x), bits), x)
        assert e_gptq < 0.8 * e_rtn


def test_output_stays_on_the_quantization_grid():
    x = correlated_inputs()
    w = RNG.normal(size=(8, 48))
    bits = 4
    w_hat = gptq_quantize(w, hessian(x), bits)
    scale = np.abs(w).max(axis=1, keepdims=True) / (2 ** (bits - 1) - 1)
    codes = w_hat / scale
    assert np.allclose(codes, np.round(codes), atol=1e-4)
    assert np.abs(codes).max() <= 7 + 1e-4


def test_dead_input_does_not_crash():
    x = correlated_inputs()
    x[:, 5] = 0.0
    w = RNG.normal(size=(8, 48))
    w_hat = gptq_quantize(w, hessian(x), bits=4)
    assert np.all(np.isfinite(w_hat))


def test_input_is_not_modified():
    x = correlated_inputs()
    w = RNG.normal(size=(8, 48))
    h = hessian(x)
    w0, h0 = w.copy(), h.copy()
    gptq_quantize(w, h, bits=4)
    assert np.array_equal(w, w0) and np.array_equal(h, h0)
