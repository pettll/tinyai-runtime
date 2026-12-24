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

Nested objects can stay as JSON in a cell or become dotted columns:

    ~<TAB>id<TAB>owner.name<TAB>owner.city
    7<TAB>Ana<TAB>Leeds

A dot in an unquoted column name always means nesting. A key that really
contains a dot is written as a JSON string, ``"owner.name"``.

An object that wraps one list of records, as most API replies do, becomes one
line with the rest of the object and the list's name, then the table:

    ~@<TAB>{"done":true}<TAB>records
    ~none<TAB>column
    cell
"""
from __future__ import annotations

from decimal import Decimal
import json
from typing import Any, Callable, Sequence

_MARK = "~"  # no JSON document starts with this character
_WRAP = _MARK + "@"
LAYOUTS = ("auto", "json", "table")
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


def _plain_name(key: str) -> bool:
    return _bare(key) and "." not in key


def _paths(record: dict[str, Any], prefix: tuple[str, ...] = ()) -> dict[tuple[str, ...], Any]:
    """Leaves of nested objects by path. An object that has no safe path stays whole."""
    found: dict[tuple[str, ...], Any] = {}
    for key, item in record.items():
        path = (*prefix, key)
        if isinstance(item, dict) and item and all(map(_plain_name, (path[0], *item))):
            found.update(_paths(item, path))
        else:
            found[path] = item
    return found


def encode_table(value: Any, missing: str = "", dotted: bool = False) -> str | None:
    """The table form, or None when the value is not a list of objects.

    ``missing`` is what a cell says when the record has no such key. ``dotted``
    gives every field of a nested object its own column.
    """
    if missing and (missing == "@" or not _bare(missing) or _is_json(missing)):
        raise ValueError("missing must be plain text that is not itself valid JSON")
    if not isinstance(value, list) or not value or not all(isinstance(r, dict) for r in value):
        return None
    flat = [_paths(r) if dotted else {(key,): item for key, item in r.items()} for r in value]
    columns = list(dict.fromkeys(path for record in flat for path in record))
    if not columns:
        return None
    header = [_MARK + missing] + [
        ".".join(path) if len(path) > 1 or _plain_name(path[0]) else _dumps(path[0]) for path in columns
    ]
    rows = [[_cell(r[path], missing) if path in r else missing for path in columns] for r in flat]
    return "\n".join("\t".join(row) for row in [header, *rows])


def encode_wrapped(value: Any, missing: str = "", dotted: bool = False) -> str | None:
    """One object around a table of its longest list of records, or None."""
    if not isinstance(value, dict):
        return None
    tables = {key: table for key, item in value.items() if (table := encode_table(item, missing, dotted))}
    if not tables:
        return None
    name = max(tables, key=lambda key: len(_dumps(value[key])))
    rest = _dumps({key: item for key, item in value.items() if key != name})
    return "\t".join([_WRAP, rest, name if _bare(name) else _dumps(name)]) + "\n" + tables[name]


def _put(record: dict[str, Any], path: Sequence[str], item: Any) -> None:
    for key in path[:-1]:
        record = record.setdefault(key, {})
        if not isinstance(record, dict):
            raise ValueError(f"{'.'.join(path)} is inside a value that is not an object")
    if path[-1] in record:
        raise ValueError(f"{'.'.join(path)} has two values in one record")
    record[path[-1]] = item


def decode(text: str) -> Any:
    """Inverse of ``encode``."""
    if not text.startswith(_MARK):
        return json.loads(text)
    if text.startswith(_WRAP + "\t"):
        first, table = text.split("\n", 1)
        _, rest, name = first.split("\t")
        return {**json.loads(rest), (json.loads(name) if name.startswith('"') else name): decode(table)}
    header, *lines = text.split("\n")
    mark, *names = header.split("\t")
    missing = mark[len(_MARK):]
    columns = [[json.loads(name)] if name.startswith('"') else name.split(".") for name in names]
    records = []
    for line in lines:
        cells = line.split("\t")
        if len(cells) != len(columns):
            raise ValueError(f"expected {len(columns)} cells, found {len(cells)}")
        record: dict[str, Any] = {}
        for path, cell in zip(columns, cells):
            if cell != missing:
                _put(record, path, _parse_cell(cell))
        records.append(record)
    return records


def encode(
    value: Any,
    cost: Callable[[str], int] = len,
    *,
    layout: str = "auto",
    missing: str = "",
    dotted: bool = False,
) -> str:
    """Cheapest encoding of a JSON value that decodes to the same value.

    ``cost`` is characters by default; pass a token counter to optimise tokens.
    ``layout`` is "json" for compact JSON only, "table" for a table wherever the
    value allows one, and "auto" for whichever is cheaper. ``dotted`` also
    proposes tables whose nested fields have their own columns. It is off by
    default: in Step 6b the models often missed that an optional nested field was
    present, and a 1.5B model read these tables badly. Raises ``ValueError`` for
    values JSON cannot carry exactly (NaN, tuples, non-string keys).
    """
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {', '.join(LAYOUTS)}")
    if not _json_shaped(value):
        raise ValueError("value is not exactly representable as JSON")
    plain = _dumps(value)
    tables = [] if layout == "json" else [
        make(value, missing, nested) for nested in ((False, True) if dotted else (False,)) for make in (encode_table, encode_wrapped)
    ]
    found = [table for table in tables if table is not None]
    proposals = found if layout == "table" and found else [plain, *found]
    kept = [text for text in proposals if same_value(decode(text), value)]
    if not kept:
        raise ValueError("no encoding of this value decodes to the same value")
    return min(kept, key=cost)


def loads_exact(text: str) -> Any:
    """``json.loads`` that refuses input a Python value cannot hold exactly.

    Plain ``json.loads`` silently keeps the last of two equal keys and rounds
    long decimals. Either would break the promise that nothing is lost.
    """
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        found = dict(items)
        if len(found) != len(items):
            names = [name for name, _ in items]
            twice = next(name for name in names if names.count(name) > 1)
            raise ValueError(f"the key {twice!r} appears twice in one object")
        return found

    def number(digits: str) -> float:
        value = float(digits)
        if value in (float("inf"), float("-inf")) or Decimal(repr(value)) != Decimal(digits):
            raise ValueError(f"the number {digits} has more digits than can be kept exactly")
        return value

    def constant(name: str) -> Any:
        raise ValueError(f"{name} is not valid JSON")

    return json.loads(text, object_pairs_hook=pairs, parse_float=number, parse_constant=constant)


def _json_shaped(value: Any) -> bool:
    if isinstance(value, dict):
        return all(isinstance(k, str) and _json_shaped(v) for k, v in value.items())
    if isinstance(value, list):
        return all(map(_json_shaped, value))
    return value is None or isinstance(value, (str, int, float))
