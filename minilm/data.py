"""Token packing and batching. YOUR implementation (Session 7, on real arrays).

Contract (pinned by tests/test_data.py):
- `tokenize_corpus(text_path, tokenizer, out_path)` writes one flat uint16
  numpy array of token ids to `out_path`. Whole file treated as one document; 
  a single eos 0 is appended at the end.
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
    with open(text_path) as f: 
        text = f.read()
    ids = tokenizer.encode(text)
    ids.append(0)
    np.array(ids, dtype=np.uint16).tofile(out_path)
    return len(ids)


class TokenDataset:
    def __init__(self, path: str, block_size: int, split: str = "train",
                 val_fraction: float = 0.01):
        data = np.memmap(path, dtype=np.uint16, mode="r")
        self.block_size = block_size
        num_tokens = len(data)
        boundary = num_tokens - int(num_tokens * val_fraction)
        self.data = data[:boundary] if split == "train" else data[boundary:]

    def get_batch(self, batch_size: int, rng: torch.Generator):
        """-> (x, y) int64 tensors, each (batch_size, block_size)."""
        x_batch = []
        y_batch = []
        starts = torch.randint(0, len(self.data) - self.block_size, (batch_size,), generator=rng)
        for i in starts:
            x = self.data[i : i + self.block_size].astype(np.int64)
            y = self.data[i + 1: i + self.block_size + 1].astype(np.int64)
            x_batch.append(x)
            y_batch.append(y)
        x_batch = torch.from_numpy(np.stack(x_batch))
        y_batch = torch.from_numpy(np.stack(y_batch))
        return (x_batch, y_batch)
