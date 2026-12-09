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
- `minilm/optim.py` — Muon, plus AdamW via torch
- `minilm/train.py` — training loop: mixed precision, grad clipping, warmup+cosine
- `minilm/sample.py` — temperature / top-p generation
- `minilm/config.py` — model/training presets (tiny / 20M / 50M)

## Quickstart

```bash
pip install -r requirements.txt
python scripts/download_data.py --valid-only   # small split for development
pytest tests/                                   # contract tests
python -m minilm.train --config tiny           # smoke run on CPU/MPS
```

## Experiment protocol

Fixed token budget per run; identical data order (seeded); only the optimizer
and its hyperparameters change. Learning rates tuned per optimizer with a short
sweep (reporting a tuned baseline is the whole point — beating an untuned AdamW
is not a result).
