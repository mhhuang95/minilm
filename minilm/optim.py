"""Optimizers. AdamW comes from torch; Muon is YOURS (port from your
optimizer/ repo — you've already implemented it there).

Contract (pinned by tests/test_train.py indirectly via the loop):
- `build_optimizer(model, cfg: TrainConfig)` returns a torch optimizer.
- Muon applies to 2-D weight matrices of the blocks only; embeddings, norms,
  biases and the head fall back to AdamW (standard Muon practice — the
  orthogonalization step only makes sense for matrices).
- Keep the Newton-Schulz iteration count and momentum as module constants so
  the experiment writeup can cite them.
"""

import torch

from .config import TrainConfig


def build_optimizer(model, cfg: TrainConfig):
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                 betas=(0.9, 0.95), weight_decay=0.1)
    if cfg.optimizer == "muon":
        raise NotImplementedError("port Muon from your optimizer repo")
    raise ValueError(f"unknown optimizer {cfg.optimizer!r}")
