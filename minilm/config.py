"""Model and training presets. Edit freely; keep tiny runnable on CPU."""

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    vocab_size: int = 4096
    block_size: int = 256      # context length
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.0


@dataclass
class TrainConfig:
    batch_size: int = 32
    max_steps: int = 2000
    lr: float = 3e-4
    warmup_steps: int = 100
    grad_clip: float = 1.0
    eval_every: int = 200
    eval_batches: int = 20
    optimizer: str = "adamw"   # "adamw" | "muon"
    seed: int = 0
    data_path: str = "data/tokens.bin"


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _tiny() -> Config:
    """Smoke-test scale: runs on CPU in minutes."""
    return Config(
        model=ModelConfig(vocab_size=512, block_size=64, n_layer=2,
                          n_head=2, n_embd=64),
        train=TrainConfig(batch_size=8, max_steps=200, warmup_steps=20,
                          eval_every=50, eval_batches=5),
    )


def _small_20m() -> Config:
    return Config(
        model=ModelConfig(vocab_size=8192, block_size=512, n_layer=8,
                          n_head=8, n_embd=448),
        train=TrainConfig(batch_size=64, max_steps=20000, warmup_steps=500),
    )


def _base_50m() -> Config:
    return Config(
        model=ModelConfig(vocab_size=8192, block_size=512, n_layer=10,
                          n_head=10, n_embd=640),
        train=TrainConfig(batch_size=64, max_steps=40000, warmup_steps=1000),
    )


PRESETS = {"tiny": _tiny, "small-20m": _small_20m, "base-50m": _base_50m}


def load(name: str) -> Config:
    if name not in PRESETS:
        raise ValueError(f"unknown config {name!r}; choose from {sorted(PRESETS)}")
    return PRESETS[name]()
