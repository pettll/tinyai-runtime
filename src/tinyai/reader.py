"""Read a request with two small predictors: what kind is it, and what are its details?

A naive Bayes classifier picks the kind, then the tagger for that kind marks the
fields. Both are established techniques. The two check each other: when requests
of a kind nearly always have a field and the tagger finds none, the kind was
probably wrong, and the answer is "none of these". Off-topic examples are an ordinary extra
class, so the reader can also answer "none of these", as it does when it is not
confident enough. Every field value is a slice of the text. Standard library only, no network access.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .datasets import IntentExample
from .semantic import BagOfWordsNaiveBayes, tokenise
from .tagger import Span, SpanTagger

_OTHER = "\x00other"  # cannot clash with a kind that a person would type
_VERSION = 1
_NEARLY_ALWAYS = 0.98


def _words_and_pairs(text: str) -> str:
    """The words and each pair of neighbours, as tokens the classifier can count."""
    words = tokenise(text)
    ends = ["", *words, ""]
    return " ".join(words + [f"{a}0x0{b}" for a, b in zip(ends, ends[1:])])


@dataclass(frozen=True)
class Request:
    """A labelled request. ``kind`` is None for an off-topic one."""
    text: str
    kind: str | None
    spans: tuple[Span, ...] = ()

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "Request":
        """From ``{"text": ..., "kind": ..., "fields": {name: words from the text}}``."""
        text, kind = row["text"], row.get("kind")
        spans = []
        for name, value in row.get("fields", {}).items():
            at = text.find(value) if value else -1
            if at < 0:
                raise ValueError(f"the value {value!r} of {name!r} does not appear in {text!r}")
            spans.append(Span(name, at, at + len(value)))
        spans.sort(key=lambda s: s.start)
        for first, second in zip(spans, spans[1:]):
            if second.start < first.end:
                raise ValueError(f"{first.field!r} and {second.field!r} overlap in {text!r}")
        return cls(text, kind, tuple(spans))


@dataclass(frozen=True)
class Reading:
    """``kind`` is None when the request is none of the known kinds, or too unsure to say."""
    kind: str | None
    confidence: float
    fields: dict[str, str] = field(default_factory=dict)


class RequestReader:
    def __init__(self, *, alpha: float = 1.0, min_confidence: float = 0.0) -> None:
        if not 0.0 <= min_confidence < 1.0:
            raise ValueError("min_confidence must be at least 0 and below 1")
        self.min_confidence = min_confidence
        self._kinds = BagOfWordsNaiveBayes(alpha=alpha)
        self._taggers: dict[str, SpanTagger] = {}
        self._need_fields: set[str] = set()

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(self._taggers)

    @property
    def parameters(self) -> int:
        return self._kinds.stored_entries + sum(t.parameters for t in self._taggers.values())

    def fit(self, requests: Sequence[Request]) -> "RequestReader":
        kinds = sorted({r.kind for r in requests if r.kind is not None})
        if not kinds:
            raise ValueError("at least one request needs a kind")
        labels = kinds + ([_OTHER] if any(r.kind is None for r in requests) else [])
        self._kinds.fit([IntentExample(_words_and_pairs(r.text), _OTHER if r.kind is None else r.kind) for r in requests], labels)
        groups = {k: [(r.text, r.spans) for r in requests if r.kind == k] for k in kinds}
        self._taggers = {k: SpanTagger().fit(rows) for k, rows in groups.items()}
        self._need_fields = {k for k, rows in groups.items() if sum(bool(s) for _, s in rows) >= _NEARLY_ALWAYS * len(rows)}
        return self

    def read(self, text: str) -> Reading:
        result = self._kinds.predict(_words_and_pairs(text))
        if result.choice == _OTHER or result.confidence < self.min_confidence:
            return Reading(None, result.confidence)
        fields = self.fields(text, result.choice)
        if not fields and result.choice in self._need_fields:
            return Reading(None, result.confidence)
        return Reading(result.choice, result.confidence, fields)

    def fields(self, text: str, kind: str) -> dict[str, str]:
        """The fields of a request whose kind is already known."""
        found: dict[str, str] = {}
        for span in self._taggers[kind].predict(text):
            found.setdefault(span.field, text[span.start:span.end])
        return found

    def save(self, path: Path) -> None:
        state = {"tinyai_reader": _VERSION, "min_confidence": self.min_confidence, "need_fields": sorted(self._need_fields), "kinds": self._kinds.state(), "taggers": {k: t.state() for k, t in self._taggers.items()}}
        path.write_text(json.dumps(state, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "RequestReader":
        state = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(state, dict) or state.get("tinyai_reader") != _VERSION:
            raise ValueError(f"{path} is not a reader saved by this version")
        reader = cls(min_confidence=state["min_confidence"])
        reader._kinds = BagOfWordsNaiveBayes.from_state(state["kinds"])
        reader._need_fields = set(state["need_fields"])
        reader._taggers = {k: SpanTagger.from_state(t) for k, t in state["taggers"].items()}
        return reader


def read_examples(lines: Iterable[str]) -> list[Request]:
    """One JSON object per line. The line number is named when one is wrong."""
    requests = []
    for number, line in enumerate(lines, 1):
        if line.strip():
            try:
                requests.append(Request.from_dict(json.loads(line)))
            except (KeyError, TypeError, AttributeError, ValueError) as error:
                reason = f"{error} is missing" if isinstance(error, KeyError) else error
                raise ValueError(f"line {number}: {reason}") from error
    return requests
