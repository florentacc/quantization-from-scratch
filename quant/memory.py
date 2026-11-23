"""Back-of-the-envelope memory model for running a transformer LM.

Three things take memory at inference time:

1. the weights:      n_params * bits_per_weight / 8
2. the KV cache:     for every layer and every past token, one key and one
                     value vector are kept so that they are not recomputed
3. the activations of the current forward pass (small for one sequence)
"""

from dataclasses import dataclass

GB = 1e9


@dataclass
class ModelShape:
    name: str
    n_params: float
    n_layer: int
    d_model: int
    n_head: int
    n_kv_head: "int | None" = None      # fewer than n_head with grouped-query attention

    @property
    def d_kv(self) -> int:
        """Width of the keys (or values) stored per layer and per token."""
        heads = self.n_kv_head or self.n_head
        return self.d_model * heads // self.n_head


def weight_bytes(n_params: float, bits_per_weight: float) -> float:
    return n_params * bits_per_weight / 8


def kv_cache_bytes(shape: ModelShape, n_tokens: int, bytes_per_value: int = 2, batch: int = 1) -> float:
    """2 (K and V) * layers * tokens * width * bytes."""
    return 2 * shape.n_layer * n_tokens * shape.d_kv * bytes_per_value * batch


def total_bytes(shape: ModelShape, bits_per_weight: float, n_tokens: int) -> float:
    return weight_bytes(shape.n_params, bits_per_weight) + kv_cache_bytes(shape, n_tokens)
