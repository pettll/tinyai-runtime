#!/usr/bin/env python3
"""Fetch the CORD v2 receipts used by experiments/receipts_benchmark.py.

Source: https://huggingface.co/datasets/naver-clova-ix/cord-v2 at a fixed revision.
Licence: CC BY 4.0 (dataset card, and https://github.com/clovaai/cord).
Credit: Park, Shin, Lee, Lee, Surh, Seo and Lee, "CORD: A Consolidated Receipt
Dataset for Post-OCR Parsing", Document Intelligence Workshop at NeurIPS 2019.
"""
from __future__ import annotations

from pathlib import Path

from huggingface_hub import hf_hub_download

REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"
FILES = [
    "data/test-00000-of-00001-9c204eb3f4e11791.parquet",
    "data/validation-00000-of-00001-cc3c5779fe22e8ca.parquet",
    *(f"data/train-0000{i}-of-00004-{h}.parquet" for i, h in enumerate(
        ["b4aaeceff1d90ecb", "7dbbe248962764c5", "688fe1305a55e5cc", "2d0cd200555ed7fd"])),
]
TARGET = Path(__file__).resolve().parents[1] / "data" / "cord"


def main() -> None:
    for name in FILES:
        hf_hub_download("naver-clova-ix/cord-v2", name, repo_type="dataset", revision=REVISION, local_dir=TARGET)
    print(f"CORD receipts ready in {TARGET}")


if __name__ == "__main__":
    main()
