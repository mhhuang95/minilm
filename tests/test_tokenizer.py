import os
import tempfile

import pytest

from minilm.tokenizer import BPETokenizer

CORPUS = ("the cat sat on the mat. the dog sat on the log. "
          "cats and dogs sit together. ") * 50


def trained(vocab_size=300):
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size)
    return tok


def test_roundtrip_lossless():
    tok = trained()
    for s in [CORPUS, "the cat", "", "completely unseen words!",
              "unicode: héllo wörld 你好 🙂", "\n\ttabs and\nnewlines"]:
        assert tok.decode(tok.encode(s)) == s


def test_vocab_size_respected():
    tok = trained(300)
    assert tok.vocab_size == 300
    assert len(tok.merges) == 300 - 256
    for tid in tok.encode(CORPUS[:200]):
        assert 0 <= tid < 300


def test_merges_actually_compress():
    tok = trained(300)
    ids = tok.encode(CORPUS)
    assert len(ids) < len(CORPUS.encode("utf-8")) * 0.8, \
        "44 merges on this repetitive corpus should compress > 20%"


def test_deterministic():
    a, b = trained(), trained()
    assert a.merges == b.merges
    assert a.encode(CORPUS[:500]) == b.encode(CORPUS[:500])


def test_save_load_roundtrip():
    tok = trained()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tok.json")
        tok.save(path)
        tok2 = BPETokenizer.load(path)
    assert tok2.merges == tok.merges
    assert tok2.encode("the cat sat") == tok.encode("the cat sat")
