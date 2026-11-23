import pytest

from quant.memory import ModelShape, kv_cache_bytes, total_bytes, weight_bytes

SHAPE = ModelShape("test", n_params=7e9, n_layer=32, d_model=4096, n_head=32)


def test_weight_bytes():
    assert weight_bytes(7e9, 16) == 14e9
    assert weight_bytes(7e9, 4) == 3.5e9


def test_kv_cache():
    # 2 * 32 layers * 4096 tokens * 4096 values * 2 bytes
    assert kv_cache_bytes(SHAPE, 4096) == 2 * 32 * 4096 * 4096 * 2
    assert kv_cache_bytes(SHAPE, 4096, batch=3) == 3 * kv_cache_bytes(SHAPE, 4096)


def test_grouped_query_attention_divides_the_cache():
    gqa = ModelShape("gqa", n_params=8e9, n_layer=32, d_model=4096, n_head=32, n_kv_head=8)
    assert kv_cache_bytes(gqa, 1000) == pytest.approx(kv_cache_bytes(SHAPE, 1000) / 4)


def test_total():
    assert total_bytes(SHAPE, 4, 0) == 3.5e9
