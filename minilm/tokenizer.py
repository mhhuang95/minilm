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
from collections import Counter


class BPETokenizer:
    def __init__(self):
        self.merges = {}        # (int, int) -> new id, in learned order
        self.vocab_size = 256

    def merge_pair(self, tokens, pair, new_token):
        new_tokens = []
        k = 0
        while k < len(tokens):
            if k + 1 < len(tokens) and (tokens[k], tokens[k+1]) == pair:
                new_tokens.append(new_token)
                k += 2
            else:
                new_tokens.append(tokens[k])
                k += 1
        return new_tokens


    def train(self, text: str, vocab_size: int) -> None:
        tokens = list(text.encode("utf-8"))
        for i in range(vocab_size - 256):
            pairs = Counter(zip(tokens, tokens[1:]))
            if not pairs:
                break
            target_pair = max(pairs, key=lambda p:(pairs[p], p))
            new_token = i + 256
            self.merges[target_pair] = new_token
            tokens = self.merge_pair(tokens, target_pair, new_token)
        self.vocab_size = 256 + len(self.merges)
        

    def encode(self, text: str) -> list[int]:
        tokens = list(text.encode("utf-8"))
        for pair, new_token in self.merges.items():
            tokens = self.merge_pair(tokens, pair, new_token)
        return tokens

    def decode(self, ids: list[int]) -> str:
        vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), new_id in self.merges.items():
            vocab[new_id] = vocab[a] + vocab[b]
        return b"".join(vocab[t] for t in ids).decode("utf-8")

    def save(self, path: str) -> None:
        obj = {"merges": [[a, b, t] for (a, b), t in self.merges.items()],
               "vocab_size":self.vocab_size,}
        with open(path, "w") as f:
            json.dump(obj, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        tok = cls()
        with open(path, "r") as f:
            data = json.load(f)
        tok.merges = {(a, b): t for a, b, t in data["merges"]}
        tok.vocab_size = data["vocab_size"]
        return tok

