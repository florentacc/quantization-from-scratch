"""Tiny Shakespeare, character level.

The text (about 1.1 MB, public domain) is downloaded once into data/.
"""

import os
import urllib.request

import numpy as np

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "data", "tinyshakespeare.txt")


def load_text() -> str:
    if not os.path.exists(PATH):
        os.makedirs(os.path.dirname(PATH), exist_ok=True)
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, PATH)
    with open(PATH, encoding="utf-8") as f:
        return f.read()


def load_splits(val_fraction: float = 0.1):
    """Return (train_ids, val_ids, chars). The last 10 % of the text is the validation set."""
    text = load_text()
    chars = sorted(set(text))
    index = {c: i for i, c in enumerate(chars)}
    ids = np.array([index[c] for c in text], dtype=np.int64)
    n_val = int(len(ids) * val_fraction)
    return ids[:-n_val], ids[-n_val:], chars
