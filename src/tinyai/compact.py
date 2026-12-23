"""Lossless compaction of JSON-shaped values before a token-billed model.

``encode`` proposes several encodings, keeps only those that ``decode`` maps
back to exactly the same value, and returns the cheapest. A weak proposal can
therefore cost tokens but can never corrupt data. The design follows Rattle's
verified zlib, where the search is an unverified heuristic behind a checked
interface; here the check runs on every call instead of being proved once.

The table form is an ordinary tab-separated layout, not a new format:

    ~<TAB>column<TAB>column
    cell<TAB>cell

A cell is JSON, or bare text when that text is not itself valid JSON. An empty
cell means that the record has no such key. A word can stand in for the empty
cell instead; the first cell of the header then names it, as in ``~none``.
"""
from __future__ import annotations

import json
from typing import Any, Callable

_MARK = "~"  # no JSON document starts with this character
_CONTROL = ("\t", "\n", "\r")


def _dumps(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:  # lone surrogates
        return json.dumps(value, separators=(",", ":"), allow_nan=False)
    return text


def same_value(left: Any, right: Any) -> bool:
    """JSON equality: unlike ``==``, keeps 1, 1.0 and true apart. Key order is ignored."""
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
    except ValueError:
        return False
    except RecursionError:
        return True
    return True


def _bare(text: str) -> bool:
    if not text or any(c in text for c in _CONTROL) or text.startswith('"'):
        return False
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _cell(value: Any, missing: str) -> str:
    if isinstance(value, str) and value != missing and _bare(value) and not _is_json(value):
        return value
    return _dumps(value)


def _parse_cell(cell: str) -> Any:
    try:
        return json.loads(cell)
    except ValueError:
        return cell


def encode_table(value: Any, missing: str = "") -> str | None:
    """The table form, or None when the value is not a list of objects.

    ``missing`` is what a cell says when the record has no such key.
    """
    if missing and (not _bare(missing) or _is_json(missing)):
        raise ValueError("missing must be plain text that is not itself valid JSON")
    if not isinstance(value, list) or not value or not all(isinstance(r, dict) for r in value):
        return None
    columns = list(dict.fromkeys(key for record in value for key in record))
    if not columns:
        return None
    header = [_MARK + missing] + [key if _bare(key) else _dumps(key) for key in columns]
    rows = [[_cell(r[key], missing) if key in r else missing for key in columns] for r in value]
    return "\n".join("\t".join(row) for row in [header, *rows])


def decode(text: str) -> Any:
    """Inverse of ``encode``."""
    if not text.startswith(_MARK):
        return json.loads(text)
    header, *lines = text.split("\n")
    mark, *names = header.split("\t")
    missing = mark[len(_MARK):]
    columns = [json.loads(name) if name.startswith('"') else name for name in names]
    records = []
    for line in lines:
        cells = line.split("\t")
        if len(cells) != len(columns):
            raise ValueError(f"expected {len(columns)} cells, found {len(cells)}")
        records.append({k: _parse_cell(c) for k, c in zip(columns, cells) if c != missing})
    return records


def encode(value: Any, cost: Callable[[str], int] = len) -> str:
    """Cheapest encoding of a JSON value that decodes to the same value.

    ``cost`` is characters by default; pass a token counter to optimise tokens.
    Raises ``ValueError`` for values JSON cannot carry exactly (NaN, tuples,
    non-string keys).
    """
    kept = []
    for candidate in (_dumps(value), encode_table(value)):
        if candidate is None:
            continue
        back = decode(candidate)
        if same_value(back, value) and _json_shaped(value):
            kept.append(candidate)
    if not kept:
        raise ValueError("value is not exactly representable as JSON")
    return min(kept, key=cost)


def _json_shaped(value: Any) -> bool:
    if isinstance(value, dict):
        return all(isinstance(k, str) and _json_shaped(v) for k, v in value.items())
    if isinstance(value, list):
        return all(map(_json_shaped, value))
    return value is None or isinstance(value, (str, int, float))
