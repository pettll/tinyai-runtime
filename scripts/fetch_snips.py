#!/usr/bin/env python3
"""Fetch the SNIPS custom-intent requests used by experiments/extract_benchmark.py.

Source: https://github.com/sonos/nlu-benchmark at a fixed commit.
Licence: CC0 1.0 Universal, read from the repository's LICENSE file.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

URL = "https://github.com/sonos/nlu-benchmark"
COMMIT = "b86ac7f1577868c42158d0dec77db50956046696"
TARGET = Path(__file__).resolve().parents[1] / "data" / "snips"


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(TARGET), *args], check=True, capture_output=True, text=True).stdout.strip()


def main() -> int:
    if not (TARGET / ".git").exists():
        TARGET.mkdir(parents=True, exist_ok=True)
        git("init", "-q")
        git("remote", "add", "origin", URL)
    git("fetch", "-q", "--depth", "1", "origin", COMMIT)
    git("checkout", "-q", "--force", COMMIT)
    if git("rev-parse", "HEAD") != COMMIT or git("status", "--porcelain"):
        print("the files do not match the fixed commit", file=sys.stderr)
        return 1
    print(f"SNIPS requests ready in {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
