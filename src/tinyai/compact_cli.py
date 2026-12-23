"""``tinyai-compact``: shorten JSON for a language model, losing nothing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .compact import LAYOUTS, decode, encode, loads_exact

DEFAULT_LAYOUT = "auto"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tinyai-compact",
        description="Shorten JSON before it goes to a language model. The result is decoded and "
        "compared with the input before it is printed, so nothing is lost.",
    )
    parser.add_argument("file", nargs="?", type=Path, help="JSON file (standard input if left out)")
    parser.add_argument("--layout", choices=LAYOUTS, default=DEFAULT_LAYOUT, help="default: %(default)s")
    parser.add_argument("--missing", default="", metavar="WORD", help="what a table says where a record has no such field (default: an empty cell)")
    parser.add_argument("--dotted", action="store_true", help="give nested fields their own columns, such as owner.name (shorter; not for very small models)")
    parser.add_argument("--decode", action="store_true", help="turn a shortened file back into JSON")
    parser.add_argument("--stats", action="store_true", help="report the size before and after on standard error")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        raw = args.file.read_bytes() if args.file else sys.stdin.buffer.read()
        # Only the final line break is dropped. A single-column table can end in empty rows.
        text = raw.decode("utf-8-sig")
        if args.decode:
            text = text[:-1] if text.endswith("\n") else text
            out = json.dumps(decode(text), indent=2, ensure_ascii=False)
        else:
            out = encode(loads_exact(text), layout=args.layout, missing=args.missing, dotted=args.dotted)
        payload = (out + "\n").encode("utf-8")
    except (OSError, ValueError, RecursionError) as error:
        print(f"tinyai-compact: {error}", file=sys.stderr)
        return 1
    sys.stdout.buffer.write(payload)
    sys.stdout.buffer.flush()
    if args.stats and text:
        change = 100 * (len(out) / len(text) - 1)
        print(f"{len(text):,} to {len(out):,} characters ({change:+.0f}%). Tokens depend on the model.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
