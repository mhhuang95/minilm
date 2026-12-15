"""Train the BPE tokenizer and tokenize a corpus into data/tokens.bin.

Provided boilerplate — the tokenizer itself lives in minilm/tokenizer.py.

Usage:
  python scripts/prepare_data.py --input data/tinystories-valid.txt \
      --vocab-size 8192
  python scripts/prepare_data.py --input data/shakespeare.txt \
      --vocab-size 512 --out data/tokens.bin

The tokenizer is trained on the first --train-chars characters (BPE merge
learning is quadratic-ish in sample size; a few hundred KB is plenty for a
stable merge table), then the whole input is encoded. Encoding is pure
Python and single-threaded: it does one sweep per learned merge, so cost
grows with vocab size as well as corpus size. Run it once per corpus and
keep the outputs; tokens.bin + tokenizer.json are portable between machines.
"""

import argparse
import os
import time

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minilm.tokenizer import BPETokenizer  # noqa: E402
from minilm.data import tokenize_corpus  # noqa: E402


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="raw text file")
    parser.add_argument("--vocab-size", type=int, default=8192,
                        help="must match the config preset's vocab_size")
    parser.add_argument("--train-chars", type=int, default=500_000,
                        help="characters used to learn the merge table")
    parser.add_argument("--out", default="data/tokens.bin")
    parser.add_argument("--tokenizer-out", default="data/tokenizer.json")
    args = parser.parse_args()

    with open(args.input) as f:
        sample = f.read(args.train_chars)

    t0 = time.time()
    tokenizer = BPETokenizer()
    tokenizer.train(sample, vocab_size=args.vocab_size)
    tokenizer.save(args.tokenizer_out)
    print(f"tokenizer: vocab_size={tokenizer.vocab_size} "
          f"in {time.time() - t0:.0f}s -> {args.tokenizer_out}", flush=True)

    t0 = time.time()
    n = tokenize_corpus(args.input, tokenizer, args.out)
    size_mb = os.path.getsize(args.out) / 1e6
    print(f"tokens: {n:,} ({size_mb:.1f} MB uint16) "
          f"in {time.time() - t0:.0f}s -> {args.out}")
