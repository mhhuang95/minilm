"""Optimizers. AdamW comes from torch; Muon uses torch.optim.Muon (torch >= 2.9).

Policy (the experiment's headline knobs live here):
- Muon applies to the 2-D weight matrices of the transformer blocks only
  (QKV, attention out, SwiGLU up/gate/down). Embeddings — including the tied
  embedding/head matrix — positional embeddings, LayerNorms and biases fall
  back to AdamW (standard Muon practice: the Newton-Schulz orthogonalization
  step only makes sense for matrices).
- Newton-Schulz iteration count and momentum are module constants below so
  the writeup can cite them.
- Each param group carries an "lr_scale"; the training loop pushes
  lr_schedule(step) * lr_scale, so Muon's peak lr = MUON_LR_MULT * cfg.lr.
  The Muon lr sweep varies MUON_LR_MULT; 1.0 means Muon runs at AdamW's peak.

Note: torch.optim.Muon does not exist before torch 2.9. The "muon" branch
fails there; the "adamw" branch and everything tests touch locally do not
reference it.
"""

import torch

from .config import TrainConfig

NS_STEPS = 5          # Newton-Schulz iterations (torch's default, pinned explicitly)
MUON_MOMENTUM = 0.95
MUON_LR_MULT = 1.0    # Muon peak lr as a multiple of cfg.lr; swept in the Muon runs


def split_params(model):
    """Partition model.parameters() into (muon_params, adamw_params).

    Muon gets the 2-D matrices inside the blocks, nothing else — so the tied
    embedding/head matrix (2-D, but outside model.blocks) stays in AdamW by
    construction. Membership is by identity: tensors don't support `in`.
    """
    muon_params = [p for p in model.blocks.parameters() if p.ndim == 2]
    muon_ids = {id(p) for p in muon_params}
    adamw_params = [p for p in model.parameters() if id(p) not in muon_ids]
    return muon_params, adamw_params


class PairedOptimizer:
    """Two optimizers behind the single-optimizer interface train() uses:
    step(), zero_grad(), param_groups. param_groups concatenates the inner
    optimizers' own group dicts (no copies), so mutating group["lr"] through
    this list lands inside the real optimizers.
    """

    def __init__(self, first, second):
        self.first = first
        self.second = second

    def step(self):
        self.first.step()
        self.second.step()

    def zero_grad(self, set_to_none: bool = True):
        self.first.zero_grad(set_to_none=set_to_none)
        self.second.zero_grad(set_to_none=set_to_none)

    @property
    def param_groups(self):
        return self.first.param_groups + self.second.param_groups

    def state_dict(self):
        return {"first": self.first.state_dict(), "second": self.second.state_dict()}

    def load_state_dict(self, state):
        self.first.load_state_dict(state["first"])
        self.second.load_state_dict(state["second"])


def build_optimizer(model, cfg: TrainConfig):
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                 betas=(0.9, 0.95), weight_decay=0.1)
    if cfg.optimizer == "muon":
        muon_params, adamw_params = split_params(model)
        muon = torch.optim.Muon(muon_params, lr=cfg.lr, momentum=MUON_MOMENTUM,
                                ns_steps=NS_STEPS, weight_decay=0.1)
        # Fallback AdamW: same hyperparameters as the pure-adamw branch, or
        # the comparison has a hidden confound.
        adamw = torch.optim.AdamW(adamw_params, lr=cfg.lr,
                                  betas=(0.9, 0.95), weight_decay=0.1)
        for group in muon.param_groups:
            group["lr_scale"] = MUON_LR_MULT
        for group in adamw.param_groups:
            group["lr_scale"] = 1.0
        return PairedOptimizer(muon, adamw)
    raise ValueError(f"unknown optimizer {cfg.optimizer!r}")
