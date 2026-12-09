"""Byte-pair encoding tokenizer. YOUR implementation (port of your BPE,
upgraded to byte level).

Contract (pinned by tests/test_tokenizer.py):
- Byte-level base vocabulary: ids 0..255 are the raw bytes, so ANY string is
  encodable with zero out-of-vocabulary cases. Merges learn ids 256+.
- `train(text, vocab_size)` learns `vocab_size - 256` merges (most frequent
  adjacent pair first; ties broken deterministically).
- `decode(encode(s)) == s` for every string s — losslessness is the whole point.
- `save(path)` / `load(path)` round-trip through JSON.
"""

import json


class BPETokenizer:
    def __init__(self):
        self.merges = {}        # (int, int) -> new id, in learned order
        self.vocab_size = 256

    def train(self, text: str, vocab_size: int) -> None:
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError

    def save(self, path: str) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        raise NotImplementedError
