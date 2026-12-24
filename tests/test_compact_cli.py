import json
from pathlib import Path

import pytest

from tinyai.compact import decode, encode, loads_exact, same_value
from tinyai.compact_cli import main

REPLY = {
    "totalSize": 2,
    "done": True,
    "records": [{"Id": "001", "Name": "Acme", "Phone": "0123"}, {"Id": "002", "Name": "none"}],
}


def test_wrapped_records_become_a_table_and_come_back() -> None:
    text = encode(REPLY, layout="table", missing="none")
    assert text == (
        '~@\t{"totalSize":2,"done":true}\trecords\n~none\tId\tName\tPhone\n'
        '001\tAcme\t0123\n002\t"none"\tnone'
    )
    assert same_value(decode(text), REPLY)


def test_layouts() -> None:
    assert encode(REPLY, layout="json") == json.dumps(REPLY, separators=(",", ":"))
    assert encode({"a": 1}, layout="table") == '{"a":1}'
    with pytest.raises(ValueError):
        encode(REPLY, layout="yaml")


@pytest.mark.parametrize("bad", ['{"a":1,"a":2}', "[0.1234567890123456789012]", "[1e999]", "[NaN]", "{"])
def test_refuses_what_it_cannot_keep(bad: str) -> None:
    with pytest.raises(ValueError):
        loads_exact(bad)


def test_exact_numbers_are_accepted() -> None:
    assert loads_exact("[1.10, 1e3, 12345678901234567890]") == [1.1, 1000.0, 12345678901234567890]


@pytest.mark.parametrize("layout", ["auto", "json", "table"])
def test_command_round_trip(tmp_path: Path, capfd: pytest.CaptureFixture[str], layout: str) -> None:
    source, short = tmp_path / "in.json", tmp_path / "short.txt"
    source.write_text(json.dumps(REPLY, indent=2), encoding="utf-8")
    assert main([str(source), "--layout", layout, "--stats"]) == 0
    out, err = capfd.readouterr()
    assert "characters (-" in err
    short.write_text(out, encoding="utf-8")
    assert main([str(short), "--decode"]) == 0
    assert same_value(json.loads(capfd.readouterr().out), REPLY)


def test_trailing_empty_rows_survive_the_command(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    records = [{"a": 1}, {}, {}]
    source, short = tmp_path / "in.json", tmp_path / "short.txt"
    source.write_text(json.dumps(records))
    assert main([str(source), "--layout", "table", "--missing", ""]) == 0
    short.write_text(capfd.readouterr().out)
    assert main([str(short), "--decode"]) == 0
    assert json.loads(capfd.readouterr().out) == records


def test_errors_are_one_line_and_nothing_is_printed(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "in.json"
    source.write_text('{"a":1,"a":2}')
    assert main([str(source)]) == 1
    out, err = capfd.readouterr()
    assert out == "" and err == "tinyai-compact: the key 'a' appears twice in one object\n"
