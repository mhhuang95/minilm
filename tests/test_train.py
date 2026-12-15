import math

import pytest
import torch

from minilm.config import load
from minilm.train import lr_schedule


def test_lr_schedule_shape():
    cfg = load("tiny").train  # warmup 20, max 200, lr from cfg
    assert lr_schedule(0, cfg) < cfg.lr * 0.1
    assert abs(lr_schedule(cfg.warmup_steps, cfg) - cfg.lr) < 1e-9
    mid = lr_schedule((cfg.warmup_steps + cfg.max_steps) // 2, cfg)
    assert 0.1 * cfg.lr < mid < cfg.lr
    end = lr_schedule(cfg.max_steps, cfg)
    assert abs(end - 0.1 * cfg.lr) < 0.02 * cfg.lr, \
        "cosine should land at 10% of peak"
    # monotone decay after warmup
    pts = [lr_schedule(s, cfg) for s in range(cfg.warmup_steps, cfg.max_steps, 10)]
    assert all(a >= b for a, b in zip(pts, pts[1:]))


@pytest.mark.slow
def test_overfit_one_batch():
    """The classic sanity check: a tiny model must memorize one batch.
    Run with: pytest -m slow tests/test_train.py
    """
    from minilm.config import ModelConfig
    from minilm.model import GPT
    from minilm.optim import build_optimizer

    torch.manual_seed(0)
    cfg = load("tiny")
    cfg.train.lr = 1e-3  # hot constant lr: memorization speed, not stability
    model = GPT(ModelConfig(vocab_size=128, block_size=32, n_layer=2,
                            n_head=2, n_embd=64))
    opt = build_optimizer(model, cfg.train)
    x = torch.randint(0, 128, (4, 32))
    for _ in range(300):
        _, loss = model(x, targets=x)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1, f"failed to overfit one batch: {loss.item():.3f}"
