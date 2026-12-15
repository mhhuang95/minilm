import torch

from minilm.config import ModelConfig
from minilm.model import GPT
from minilm.optim import PairedOptimizer, split_params


def _tiny_model():
    return GPT(ModelConfig(vocab_size=128, block_size=32, n_layer=2,
                           n_head=2, n_embd=64))


def test_split_params():
    model = _tiny_model()
    muon_params, adamw_params = split_params(model)

    # Muon gets 2-D matrices only.
    assert all(p.ndim == 2 for p in muon_params)

    # 5 matrices per block (qkv, attn out, SwiGLU up/gate/down) x 2 layers.
    assert len(muon_params) == 10

    # Nothing lost, nothing doubled (parameters() dedupes the tied matrix).
    assert len(muon_params) + len(adamw_params) == len(list(model.parameters()))

    # The tied embedding/head matrix lands in AdamW, never in Muon.
    muon_ids = {id(p) for p in muon_params}
    adamw_ids = {id(p) for p in adamw_params}
    assert id(model.tok_emb.weight) in adamw_ids
    assert id(model.tok_emb.weight) not in muon_ids


def test_paired_optimizer_groups_are_live():
    # Plumbing test with two AdamWs: valid on any torch version.
    model = _tiny_model()
    muon_params, adamw_params = split_params(model)
    opt = PairedOptimizer(
        torch.optim.AdamW(muon_params, lr=1.0),
        torch.optim.AdamW(adamw_params, lr=1.0),
    )

    # The concatenated view covers every parameter exactly once.
    n = sum(len(g["params"]) for g in opt.param_groups)
    assert n == len(list(model.parameters()))

    # Mutating a group dict through the wrapper reaches the inner optimizer
    # (the lr push in train() depends on this).
    for group in opt.param_groups:
        group["lr"] = 0.125
    assert all(g["lr"] == 0.125 for g in opt.first.param_groups)
    assert all(g["lr"] == 0.125 for g in opt.second.param_groups)

    # step()/zero_grad() drive both halves.
    x = torch.randint(0, 128, (2, 32))
    _, loss = model(x, x)
    loss.backward()
    opt.step()
    opt.zero_grad()
    assert all(p.grad is None for p in model.parameters())
