"""Training loop. YOUR implementation (Session 6, for real).

Provided: CLI, device pick, seeding, checkpoint paths.
Yours: lr_schedule, evaluate, the loop itself.

Contract (pinned by tests/test_train.py):
- `lr_schedule(step, cfg)` — linear warmup to cfg.lr over warmup_steps, then
  cosine decay to 10% of peak at max_steps (you wrote exactly this in
  Session 6; keep the same shape).
- `evaluate(model, dataset, cfg, rng)` — mean val loss over cfg.eval_batches
  batches, model restored to train mode after.
- `train(cfg)` — seeded end to end: same cfg + seed => same loss trajectory.
  Logs step, lr, train loss, val loss, tokens/sec to stdout AND appends to
  runs/<name>.jsonl (one JSON object per eval) — the experiment plots are
  built from these files, so treat the log format as an interface.
- Mixed precision via torch.autocast on cuda; plain fp32 on mps/cpu.
- Clip gradients by global norm (cfg.grad_clip) every step.
"""

import argparse
import json
import math
import os
import time

import torch

from .config import Config, load
from .data import TokenDataset
from .model import GPT
from .optim import build_optimizer


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def lr_schedule(step: int, cfg) -> float:
    if step < cfg.warmup_steps:
        progress = (step + 1) / (cfg.warmup_steps + 1)
        return cfg.lr * progress
    elif step <= cfg.max_steps:
        end_lr = 0.1 * cfg.lr
        progress = (math.cos(math.pi * (step - cfg.warmup_steps) / (cfg.max_steps - cfg.warmup_steps)) + 1) / 2
        return end_lr + (cfg.lr - end_lr) * progress
    else:
        return 0.1 * cfg.lr


@torch.no_grad()
def evaluate(model, dataset, cfg, rng) -> float:
    model.eval()
    losses = []
    for _ in range(cfg.eval_batches):
        x_batch, y_batch = dataset.get_batch(cfg.batch_size, rng)
        _, loss = model(x_batch, y_batch)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def train(cfg: Config, run_name: str = "run") -> None:
    raise NotImplementedError


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="tiny")
    parser.add_argument("--optimizer", default=None, help="override preset")
    parser.add_argument("--name", default=None, help="run name for the log")
    args = parser.parse_args()

    cfg = load(args.config)
    if args.optimizer:
        cfg.train.optimizer = args.optimizer
    name = args.name or f"{args.config}-{cfg.train.optimizer}"
    os.makedirs("runs", exist_ok=True)
    train(cfg, run_name=name)
