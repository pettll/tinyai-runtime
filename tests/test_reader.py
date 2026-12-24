import json
from pathlib import Path

import pytest

from tinyai.reader import Request, RequestReader, read_examples
from tinyai.reader_cli import main

CITIES = ["Leeds", "York", "Bath", "Truro"]
ROWS = (
    [{"text": f"weather in {c}", "kind": "weather", "fields": {"city": c}} for c in CITIES]
    + [{"text": f"play {a} please", "kind": "music", "fields": {"artist": a}} for a in ("Blur", "Pulp", "Suede", "Elbow")]
    + [{"text": t, "kind": None} for t in ("what is my bank balance", "how old is the moon", "translate this")]
)


@pytest.fixture
def reader() -> RequestReader:
    return RequestReader().fit([Request.from_dict(r) for r in ROWS])


def test_picks_the_kind_and_its_fields(reader: RequestReader) -> None:
    reading = reader.read("weather in Derby")
    assert (reading.kind, reading.fields) == ("weather", {"city": "Derby"})
    assert reader.read("play Oasis please").fields == {"artist": "Oasis"}


def test_refuses_off_topic_requests(reader: RequestReader) -> None:
    reading = reader.read("what is the moon")
    assert reading.kind is None and reading.fields == {}


def test_the_tagger_can_overrule_the_kind(reader: RequestReader) -> None:
    reader._taggers["weather"].predict = lambda text: []  # type: ignore[method-assign]
    assert reader.read("weather in Derby").kind is None


def test_a_saved_reader_reads_the_same(reader: RequestReader, tmp_path: Path) -> None:
    reader.save(tmp_path / "model.json")
    again = RequestReader.load(tmp_path / "model.json")
    for text in ("weather in Derby", "play Oasis please", "how is the moon", "???"):
        first, second = reader.read(text), again.read(text)
        assert (first.kind, first.fields) == (second.kind, second.fields)
        assert first.confidence == pytest.approx(second.confidence)
    assert again.parameters == reader.parameters


@pytest.mark.parametrize("row", [
    {"text": "weather in Leeds", "kind": "weather", "fields": {"city": "York"}},
    {"text": "weather in Leeds", "kind": "weather", "fields": {"a": "in Leeds", "b": "Leeds"}},
])
def test_refuses_labels_that_do_not_fit_the_text(row: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="line 1"):
        read_examples([json.dumps(row)])


def test_answers_none_when_not_confident_enough() -> None:
    sure = RequestReader(min_confidence=0.999).fit([Request.from_dict(r) for r in ROWS])
    assert sure.read("???").kind is None
    with pytest.raises(ValueError):
        RequestReader(min_confidence=1.0)


def test_refuses_training_without_a_kind() -> None:
    with pytest.raises(ValueError):
        RequestReader().fit([Request("hello", None)])


def test_command_trains_saves_and_reads(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    examples, model = tmp_path / "examples.jsonl", tmp_path / "model.json"
    examples.write_text("\n".join(map(json.dumps, ROWS)))
    assert main([str(model), "--train", str(examples), "--min-confidence", "0.5"]) == 0
    assert main([str(model), "weather", "in", "Derby"]) == 0
    assert json.loads(capsys.readouterr().out)["fields"] == {"city": "Derby"}


def test_command_explains_a_wrong_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "x.json").write_text("{}")
    assert main([str(tmp_path / "x.json"), "hi"]) == 1
    assert "not a reader" in capsys.readouterr().err
