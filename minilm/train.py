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
import platform
import time

import torch

from .config import Config, load
from .data import TokenDataset
from .model import GPT
from .optim import build_optimizer
from contextlib import nullcontext


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    # mps only on Apple Silicon: on Intel Macs (last supported torch is 2.2.x)
    # SDPA silently returns wrong values for seq len >= 64.
    if torch.backends.mps.is_available() and platform.machine() == "arm64":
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
    device = next(model.parameters()).device
    losses = []
    for _ in range(cfg.eval_batches):
        x_batch, y_batch = dataset.get_batch(cfg.batch_size, rng)
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        _, loss = model(x_batch, y_batch)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def train(cfg: Config, run_name: str = "run") -> None:
    torch.manual_seed(cfg.train.seed)
    device = pick_device()
    ctx = (torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext())
    model = GPT(cfg.model)
    model = model.to(device)
    dataset = TokenDataset(cfg.train.data_path, cfg.model.block_size, split="train")
    val_dataset = TokenDataset(cfg.train.data_path, cfg.model.block_size, split="val")
    optimizer = build_optimizer(model, cfg.train)
    rng = torch.Generator()
    rng.manual_seed(cfg.train.seed)
    eval_rng = torch.Generator()
    eval_rng.manual_seed(cfg.train.seed + 1)
    t_last = time.time()
    token_since = 0

    with open(f"runs/{run_name}.jsonl", "w") as f:
        for step in range(cfg.train.max_steps):
            lr = lr_schedule(step, cfg.train)
            for group in optimizer.param_groups:
                group["lr"] = lr * group.get("lr_scale", 1.0)
            x_batch, y_batch = dataset.get_batch(cfg.train.batch_size, rng)
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            with ctx:
                logits, loss = model(x_batch, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            optimizer.step()
            optimizer.zero_grad()
            token_since += cfg.train.batch_size * cfg.model.block_size

            if step % cfg.train.eval_every == 0:
                eval_rng.manual_seed(cfg.train.seed + 1)
                val_loss = evaluate(model, val_dataset, cfg.train, eval_rng)
                dt = time.time() - t_last
                tok_per_sec = token_since / dt if dt > 0 else 0.0
                metrics = {
                    "step": step,
                    "lr": lr,
                    "loss": loss.item(),
                    "val_loss": val_loss,
                    "tok_per_sec": tok_per_sec,
                }
                f.write(json.dumps(metrics) + "\n")
                f.flush()
                print("Step:", step, "lr:", lr, "loss:", loss.item(), "val_loss:", val_loss, "tok_per_sec:", tok_per_sec)
                token_since = 0
                t_last = time.time()
        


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
