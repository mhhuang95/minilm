"""Token packing and batching. YOUR implementation (Session 7, on real arrays).

Contract (pinned by tests/test_data.py):
- `tokenize_corpus(text_path, tokenizer, out_path)` writes one flat uint16
  numpy array of token ids to `out_path` (documents separated by eos id 0 —
  or your chosen separator; document it here).
- `TokenDataset(path, block_size, split, val_fraction=0.01)` memory-maps the
  array and serves (x, y) pairs where y is x shifted one position left —
  next-token prediction. Train/val split by position (val = final fraction).
- `get_batch(rng)` returns torch tensors x, y of shape (batch_size, block_size),
  sampled at uniformly random offsets with the CALLER's torch.Generator, so a
  seeded run is exactly reproducible.
"""

import numpy as np
import torch


def tokenize_corpus(text_path: str, tokenizer, out_path: str) -> int:
    """Returns the number of tokens written."""
    raise NotImplementedError


class TokenDataset:
    def __init__(self, path: str, block_size: int, split: str = "train",
                 val_fraction: float = 0.01):
        raise NotImplementedError

    def get_batch(self, batch_size: int, rng: torch.Generator):
        """-> (x, y) int64 tensors, each (batch_size, block_size)."""
        raise NotImplementedError
