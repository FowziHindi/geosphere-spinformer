"""Download TinyStoriesV2-GPT4-valid.txt into data/tinystories_v2_22mb.txt (cross-platform, stdlib only)."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "tinystories_v2_22mb.txt"
MIN_BYTES = 20_000_000


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.exists() and OUT_PATH.stat().st_size >= MIN_BYTES:
        size = OUT_PATH.stat().st_size
        print(f"Already present: {OUT_PATH} ({size:,} bytes)")
        return
    print(f"Downloading {URL} -> {OUT_PATH} ...")
    urllib.request.urlretrieve(URL, OUT_PATH)
    size = OUT_PATH.stat().st_size
    assert size >= MIN_BYTES, f"Downloaded file too small: {size} bytes"
    sha = hashlib.sha256(OUT_PATH.read_bytes()).hexdigest()
    print(f"Downloaded {size:,} bytes | sha256={sha}")


if __name__ == "__main__":
    main()
