"""Generation. YOUR implementation (Sessions 2 + 5, in torch).

Contract (pinned by tests/test_model.py::test_generate):
- `generate(model, idx, max_new_tokens, temperature=1.0, top_p=1.0, rng=None)`
  extends idx (B, T) autoregressively; crop the context to block_size; sample
  from the temperature-scaled, top-p-truncated distribution using the given
  torch.Generator (greedy when temperature == 0).
- Returns (B, T + max_new_tokens) int64.
"""

import torch
import torch.nn.functional as F


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_p=1.0, rng=None):
    
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.pos_emb.num_embeddings:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]
        if temperature == 0:
            next_tok = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = F.softmax(logits / temperature, dim = -1)
            sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cum = torch.cumsum(sorted_probs, dim=-1)
            mask = (cum - sorted_probs) >= top_p
            sorted_probs = sorted_probs.masked_fill(mask, 0.0)
            sample = torch.multinomial(sorted_probs, 1, generator=rng)
            next_tok = torch.gather(sorted_idx, -1, sample)
        idx = torch.cat([idx, next_tok], dim=1)
    return idx
        


