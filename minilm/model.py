"""GPT-style decoder. YOUR implementation (Session 3, in torch this time).

Contract (pinned by tests/test_model.py):
- `GPT(cfg: ModelConfig)` with learned token + position embeddings, n_layer
  pre-norm blocks (causal self-attention + MLP, residuals around each), a
  final LayerNorm, and a linear head tied to the token embedding (weight
  tying — document if you choose otherwise). FFN is SwiGLU (LLaMA-style, 
  hidden ≈ 8/3 * n_embd, bias-free) rather than the classic 4* GELU MLP.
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
import torch.nn.functional as F

from .config import ModelConfig


class MultiheadAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.d_model = cfg.n_embd
        self.n_head = cfg.n_head
        assert self.d_model % self.n_head == 0
        self.head_dim = self.d_model // self.n_head
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.linear_out = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(self.d_model, dim=-1)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, D)

        out = self.linear_out(out)
        return out


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.d_ff = int(8 / 3 * cfg.n_embd)
        self.up = nn.Linear(cfg.n_embd, self.d_ff, bias=False)
        self.gate = nn.Linear(cfg.n_embd, self.d_ff, bias=False)
        self.down = nn.Linear(self.d_ff, cfg.n_embd, bias=False)

    def forward(self, x):
        out = self.down(F.silu(self.gate(x)) * self.up(x))
        return out


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.layernorm_1 = nn.LayerNorm(cfg.n_embd)
        self.layernorm_2 = nn.LayerNorm(cfg.n_embd)
        self.attn = MultiheadAttention(cfg)
        self.ffn = SwiGLU(cfg)

    def forward(self, x):
        x = x + self.attn(self.layernorm_1(x))
        x = x + self.ffn(self.layernorm_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = self.pos_emb(torch.arange(T, device=idx.device))
        x = pos + self.tok_emb(idx)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
