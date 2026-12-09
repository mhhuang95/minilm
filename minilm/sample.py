"""Generation. YOUR implementation (Sessions 2 + 5, in torch).

Contract (pinned by tests/test_model.py::test_generate):
- `generate(model, idx, max_new_tokens, temperature=1.0, top_p=1.0, rng=None)`
  extends idx (B, T) autoregressively; crop the context to block_size; sample
  from the temperature-scaled, top-p-truncated distribution using the given
  torch.Generator (greedy when temperature == 0).
- Returns (B, T + max_new_tokens) int64.
"""

import torch


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_p=1.0, rng=None):
    raise NotImplementedError
