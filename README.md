# minilm

Small decoder-only language models trained from scratch, built to run one real
experiment: **Muon vs AdamW at a fixed token budget**.

## Result

> _Placeholder — this section leads with the headline chart once the experiment runs:_
> _loss vs tokens for Muon and AdamW at 20M and 50M params, plus a wall-clock/memory table._

| optimizer | params | tokens | final val loss | wall-clock |
| --- | --- | --- | --- | --- |
| AdamW | 20M | TBD | TBD | TBD |
| Muon | 20M | TBD | TBD | TBD |

## What's here

- `minilm/tokenizer.py` — byte-pair encoding tokenizer, trained on the corpus
- `minilm/data.py` — token packing and deterministic batching
- `minilm/model.py` — GPT-style decoder (attention, MLP, residuals, norm)
- `minilm/optim.py` — Muon (torch.optim.Muon + param split), AdamW via torch
- `minilm/train.py` — training loop: mixed precision, grad clipping, warmup+cosine
- `minilm/sample.py` — temperature / top-p generation
- `minilm/config.py` — model/training presets (tiny / 20M / 50M)

## Quickstart (any machine)

```bash
pip install -r requirements.txt
pytest tests/                                   # contract tests, CPU, ~5s
python scripts/download_data.py --valid-only    # ~22MB TinyStories valid split
python scripts/prepare_data.py --input data/tinystories-valid.txt --vocab-size 512
python -m minilm.train --config tiny            # smoke run, a few minutes on CPU
pytest -m slow tests/test_train.py              # overfit-one-batch sanity check
```

A healthy smoke run starts at loss ≈ ln(vocab_size) and falls visibly within
200 steps. Two runs with the same config produce bit-identical loss columns.

## Running the experiment

### 1. Requirements on the training box

- CUDA GPU. The loop uses bf16 autocast on cuda and plain fp32 elsewhere.
- **torch ≥ 2.9 for the Muon runs** (`torch.optim.Muon`; the AdamW baseline
  runs on any torch ≥ 2.2).
- `pip install -r requirements.txt` covers the rest (numpy, pytest).

### 2. Data

```bash
python scripts/download_data.py            # TinyStories train split, ~2.2GB
python scripts/prepare_data.py --input data/tinystories-train.txt --vocab-size 8192
```

`--vocab-size` must match the config preset (`small-20m` and `base-50m` use
8192; `tiny` uses 512). The script writes `data/tokenizer.json` and
`data/tokens.bin` (uint16 token ids; the memmap the loader samples from).

**Cost warning:** encoding is pure Python and does one sweep per learned
merge, so the full train split at vocab 8192 takes a long time. Tokenize
once, then copy `data/tokens.bin` + `data/tokenizer.json` to other machines
instead of re-running (the output is deterministic for a given input and
vocab size). For a cheaper first pass, tokenize a slice:
`head -c 500000000 data/tinystories-train.txt > data/train-slice.txt` and
prepare that — batches are sampled with replacement, so the corpus can be
smaller than the token budget (the model just sees repeated data sooner).

### 3. Token budget

The budget is fixed by the preset: `batch_size × block_size × max_steps`.

| preset | params | batch | block | steps | tokens |
| --- | --- | --- | --- | --- | --- |
| small-20m | 23.2M | 64 | 512 | 20,000 | 655M |
| base-50m | 54.7M | 64 | 512 | 40,000 | 1.31B |

Both optimizers run the same preset, same seed, same data order; only the
optimizer changes. That is the entire experimental contrast.

### 4. Runs

```bash
# baseline
python -m minilm.train --config small-20m --optimizer adamw --name 20m-adamw

# muon (torch >= 2.9)
python -m minilm.train --config small-20m --optimizer muon --name 20m-muon-x1
```

Each run appends one JSON object per eval (every `eval_every` steps) to
`runs/<name>.jsonl` and mirrors it to stdout:

```json
{"step": 200, "lr": 0.0003, "loss": 4.1, "val_loss": 4.2, "tok_per_sec": 150000.0}
```

Val loss is computed on the same fixed batches at every eval (the eval RNG is
re-seeded per eval), so val curves are comparable point by point across runs.

### 5. Muon learning-rate sweep

Muon's useful peak lr is much higher than AdamW's, so a tuned comparison
sweeps it. The knob is `MUON_LR_MULT` in `minilm/optim.py`: every param
group carries an `lr_scale`, and the loop pushes
`lr_schedule(step) × lr_scale`, so Muon's peak lr is `MUON_LR_MULT × cfg.lr`
while the AdamW fallback params (embeddings, norms, tied head) stay at
`cfg.lr`. Suggested sweep:

```bash
for mult in 1 8 32 64; do
    sed -i "s/^MUON_LR_MULT = .*/MUON_LR_MULT = ${mult}.0/" minilm/optim.py
    python -m minilm.train --config small-20m --optimizer muon --name 20m-muon-x${mult}
done
```

Newton-Schulz steps and momentum are pinned in the same file
(`NS_STEPS = 5`, `MUON_MOMENTUM = 0.95`).

### 6. Reading results

Every plot comes from the jsonl files:

```python
import json, glob
for path in sorted(glob.glob("runs/20m-*.jsonl")):
    rows = [json.loads(line) for line in open(path)]
    print(path, "final val:", rows[-1]["val_loss"])
```

Tokens at step s = `s × batch_size × block_size`, so "loss vs tokens" is a
relabeling of the step axis. Report the best-sweep Muon run against the
AdamW baseline at equal tokens, plus wall-clock and peak memory
(`torch.cuda.max_memory_allocated()` after the run, or `nvidia-smi` sampling).

### Reproducibility notes

- Seeding is end to end: model init from `cfg.train.seed`, training batches
  from a dedicated generator, eval batches from a re-seeded eval generator.
  Same config + seed ⇒ same loss trajectory (`tok_per_sec` is wall-clock and
  will differ).
- Gradients are clipped by global norm (`grad_clip = 1.0`) every step.
- Device pick order is cuda → mps → cpu; mps is used only on Apple Silicon
  (Intel-Mac torch is capped at 2.2.x, where mps SDPA silently returns wrong
  values for sequence length ≥ 64).

## Experiment protocol

Fixed token budget per run; identical data order (seeded); only the optimizer
and its hyperparameters change. Learning rates tuned per optimizer with a short
sweep (reporting a tuned baseline is the whole point — beating an untuned AdamW
is not a result).
