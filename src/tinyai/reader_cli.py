"""``tinyai-read``: train a request reader on your own examples, then use it."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Sequence

from .reader import RequestReader, read_examples


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tinyai-read", description="Say what kind of request a text is and pull out its details, with small local models.",
        epilog='Examples are one JSON object per line: {"text": "weather in Leeds", "kind": "weather", "fields": {"city": "Leeds"}}. '
               "Use null as the kind of an off-topic example.")
    parser.add_argument("model", type=Path, help="the saved reader")
    parser.add_argument("text", nargs="*", help="a request (one per line on standard input if left out)")
    parser.add_argument("--train", type=Path, metavar="EXAMPLES", help="make the model from this file first")
    parser.add_argument("--min-confidence", type=float, default=0.6, metavar="P", help="with --train: answer null below this (default: %(default)s)")
    args = parser.parse_args(argv)
    try:
        if args.train:
            examples = read_examples(args.train.read_text(encoding="utf-8").splitlines())
            reader = RequestReader(min_confidence=args.min_confidence).fit(examples)
            reader.save(args.model)
            print(f"trained on {len(examples)} examples: {', '.join(reader.kinds)}", file=sys.stderr)
            if not args.text:
                return 0
        reader = RequestReader.load(args.model)
        texts = [" ".join(args.text)] if args.text else (line.rstrip("\n") for line in sys.stdin)
        for text in texts:
            if text.strip():
                print(json.dumps(asdict(reader.read(text)), ensure_ascii=False))
    except (OSError, ValueError, KeyError) as error:
        print(f"tinyai-read: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
