"""Download TinyStories into data/. Provided boilerplate — no ML here.

Usage:
  python scripts/download_data.py --valid-only   # ~22MB, enough for dev
  python scripts/download_data.py                # + ~2GB train split
"""

import argparse
import os
import urllib.request

BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
FILES = {
    "valid": ("TinyStories-valid.txt", "data/tinystories-valid.txt"),
    "train": ("TinyStories-train.txt", "data/tinystories-train.txt"),
}


def fetch(remote: str, local: str) -> None:
    if os.path.exists(local):
        print(f"{local} already exists, skipping")
        return
    url = f"{BASE}/{remote}"
    print(f"downloading {url} -> {local}")

    def hook(blocks, block_size, total):
        done = blocks * block_size
        if total > 0 and blocks % 2000 == 0:
            print(f"  {done / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)

    urllib.request.urlretrieve(url, local, reporthook=hook)
    print(f"done: {os.path.getsize(local) / 1e6:.1f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--valid-only", action="store_true")
    args = parser.parse_args()

    os.makedirs("data", exist_ok=True)
    fetch(*FILES["valid"])
    if not args.valid_only:
        fetch(*FILES["train"])
