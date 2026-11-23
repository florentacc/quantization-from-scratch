"""Packing of 4-bit codes: two values per byte.

NumPy has no int4 dtype, so an "int4" array is really stored as int8 and
wastes half of every byte. Packing is what makes the memory saving real.

Layout: element 2k goes in the low nibble, element 2k+1 in the high nibble.
"""

import numpy as np


def pack_int4(q: np.ndarray) -> np.ndarray:
    """Pack signed 4-bit codes (range -8..7) into a flat uint8 array."""
    q = np.asarray(q).ravel()
    if q.min() < -8 or q.max() > 7:
        raise ValueError("codes must fit in signed 4 bits (-8..7)")
    nibbles = (q.astype(np.int16) & 0x0F).astype(np.uint8)   # two's complement
    if nibbles.size % 2:                                    # odd length: pad
        nibbles = np.append(nibbles, np.uint8(0))
    low, high = nibbles[0::2], nibbles[1::2]
    return low | (high << 4)


def unpack_int4(packed: np.ndarray, n: int) -> np.ndarray:
    """Inverse of pack_int4. `n` is the original number of elements."""
    packed = np.asarray(packed, dtype=np.uint8)
    nibbles = np.empty(packed.size * 2, dtype=np.int16)
    nibbles[0::2] = packed & 0x0F
    nibbles[1::2] = packed >> 4
    nibbles = nibbles[:n]
    nibbles[nibbles >= 8] -= 16                              # sign extension
    return nibbles.astype(np.int8)
