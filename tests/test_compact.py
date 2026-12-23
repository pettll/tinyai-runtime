import json
import random

import pytest

from tinyai.compact import decode, encode, encode_table, encode_wrapped, same_value

TEXTS = [
    "", " ", "plain text", "12", "1.0", "true", "null", "NaN", "-", "~", "~\tx", '"quoted"', "[1]",
    "a\tb", "a\nb", "a\rb", " 5", "x ", "\u2028", "caf\u00e9", "\U0001f600", "\ud800", "\\n", "none", "[" * 5000, "9" * 5000,
]


def random_value(rng: random.Random, depth: int = 0) -> object:
    kind = rng.randrange(8 if depth < 3 else 6)
    if kind == 0:
        return None
    if kind == 1:
        return rng.random() < 0.5
    if kind == 2:
        return rng.randint(-(10**18), 10**18)
    if kind == 3:
        return rng.choice([0.0, -0.0, 1.0, 1e300, 5e-324, rng.uniform(-9, 9)])
    if kind in (4, 5):
        return rng.choice(TEXTS)
    if kind == 6:
        return [random_value(rng, depth + 1) for _ in range(rng.randrange(4))]
    return {rng.choice(TEXTS): random_value(rng, depth + 1) for _ in range(rng.randrange(4))}


def random_records(rng: random.Random) -> list[dict[str, object]]:
    keys = rng.sample(TEXTS, rng.randint(1, 5))
    return [
        {k: random_value(rng, 2) for k in keys if rng.random() < 0.7} for _ in range(rng.randint(1, 5))
    ]


def test_round_trip_on_generated_values() -> None:
    rng = random.Random(20250921)
    for _ in range(3000):
        value = random_value(rng)
        assert same_value(decode(encode(value)), value)


def test_table_itself_round_trips_without_the_fallback() -> None:
    rng = random.Random(20250922)
    tables = 0
    for _ in range(3000):
        records = random_records(rng)
        for missing in ("", "none"):
            table = encode_table(records, missing)
            if table is not None:
                tables += 1
                assert same_value(decode(table), records)
    assert tables > 4000


def test_wrapped_table_round_trips_on_generated_values() -> None:
    rng = random.Random(20250923)
    wrapped = 0
    for _ in range(2000):
        value = {rng.choice(TEXTS): random_value(rng, 2) for _ in range(rng.randrange(4))}
        value[rng.choice(TEXTS)] = random_records(rng)
        for missing in ("", "none"):
            text = encode_wrapped(value, missing)
            if text is not None:
                wrapped += 1
                assert same_value(decode(text), value)
    assert wrapped > 3000


def test_flat_records_become_a_table_and_types_survive() -> None:
    records = [{"id": n, "zip": "01234", "ok": True, "rate": 1.0} for n in range(3)]
    text = encode(records)
    assert text.startswith("~\tid\tzip\tok\trate\n0\t01234\t")
    assert json.dumps(decode(text)) == json.dumps(records)


def test_missing_empty_and_null_stay_distinct() -> None:
    records = [{"a": "", "b": None}, {"a": "x"}, {}]
    assert decode(encode_table(records) or "") == records


def test_missing_word_is_named_and_never_confused_with_data() -> None:
    records = [{"a": "none", "b": None}, {"b": "x"}]
    text = encode_table(records, "none")
    assert text == '~none\ta\tb\n"none"\tnull\nnone\tx'
    assert decode(text) == records


@pytest.mark.parametrize("missing", ["null", "0", "a\tb", '"x"'])
def test_refuses_an_ambiguous_missing_word(missing: str) -> None:
    with pytest.raises(ValueError):
        encode_table([{"a": 1}], missing)


def test_cost_function_chooses_the_encoding() -> None:
    records = [{"a": 1}, {"a": 2}]
    assert encode(records, cost=lambda t: t.startswith("~")) == '[{"a":1},{"a":2}]'
    assert encode(records, cost=lambda t: not t.startswith("~")).startswith("~")


@pytest.mark.parametrize("value", [float("nan"), (1, 2), {1: "a"}, [{"a": (1,)}]])
def test_refuses_values_json_cannot_carry(value: object) -> None:
    with pytest.raises(ValueError):
        encode(value)


def test_malformed_table_is_refused() -> None:
    with pytest.raises(ValueError):
        decode("~\ta\tb\n1")
