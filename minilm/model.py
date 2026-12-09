"""GPT-style decoder. YOUR implementation (Session 3, in torch this time).

Contract (pinned by tests/test_model.py):
- `GPT(cfg: ModelConfig)` with learned token + position embeddings, n_layer
  pre-norm blocks (causal self-attention + MLP, residuals around each), a
  final LayerNorm, and a linear head tied to the token embedding (weight
  tying — document if you choose otherwise).
- `forward(idx, targets=None)`:
    idx (B, T) int64 -> logits (B, T, vocab_size);
    with targets (B, T), also returns mean cross-entropy loss (else None).
- Causal: logits at position t must not depend on tokens at positions > t
  (the tests check this directly by editing a future token).
- Use torch.nn.functional.scaled_dot_product_attention with is_causal=True
  for the attention core — you have hand-rolled it enough times; here you
  get the fused kernel. The projections, head reshape, residual wiring and
  norms are still yours.
"""

import torch
import torch.nn as nn

from .config import ModelConfig


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        raise NotImplementedError

    def forward(self, idx, targets=None):
        raise NotImplementedError

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
