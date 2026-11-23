"""Tests on a tiny random model (no training, no download)."""

import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lm.model import Config, TinyGPT  # noqa: E402
from lm.quantize import evaluate, linear_layers, quantize_gptq, quantize_rtn  # noqa: E402

CFG = Config(vocab_size=20, block_size=16, n_layer=2, n_head=2, n_embd=32)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return TinyGPT(CFG).eval()


def ids(n=400):
    return np.random.default_rng(0).integers(0, CFG.vocab_size, size=n)


def test_forward_shape(model):
    x = torch.zeros((3, 16), dtype=torch.long)
    assert model(x).shape == (3, 16, CFG.vocab_size)


def test_linear_layers_are_found_in_forward_order(model):
    names = [n for n, _ in linear_layers(model)]
    assert names[:4] == ["blocks.0.attn.qkv", "blocks.0.attn.proj", "blocks.0.mlp.fc", "blocks.0.mlp.proj"]
    assert names[-1] == "head" and len(names) == 9


def test_8_bits_barely_changes_the_loss(model):
    base = evaluate(model, ids())
    q = quantize_rtn(copy.deepcopy(model), 8)
    assert abs(evaluate(q, ids()) - base) < 1e-2


def test_only_filter(model):
    q = quantize_rtn(copy.deepcopy(model), 2, only="head")
    for (name, a), (_, b) in zip(linear_layers(model), linear_layers(q)):
        assert torch.equal(a.weight, b.weight) == (name != "head")


def test_gptq_runs_and_changes_every_layer(model):
    calib = torch.from_numpy(ids(16 * 8).reshape(8, 16))
    q = quantize_gptq(copy.deepcopy(model), calib, 4)
    for (_, a), (_, b) in zip(linear_layers(model), linear_layers(q)):
        assert not torch.equal(a.weight, b.weight)
        assert torch.isfinite(b.weight).all()
