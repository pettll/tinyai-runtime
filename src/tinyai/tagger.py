"""Extract fields by marking words, not by writing text.

An averaged perceptron tagger (Collins, 2002) over begin/inside/outside labels
with Viterbi decoding: an established technique, standard library only. A value
is always a slice of the input, so it can be the wrong slice but never invented.
"""
from __future__ import annotations

from collections import defaultdict
import random
import re
from typing import Any, Mapping, NamedTuple, Sequence

_WORD = re.compile(r"\w+(?:['\u2019]\w+)*|[^\w\s]")
_START = "<s>"


class Span(NamedTuple):
    field: str
    start: int
    end: int


def locate_values(text: str, values: Mapping[str, str]) -> tuple[list[Span], list[str]]:
    """Find written values in ``text``: the spans, and the fields whose value has no place.

    Case is ignored and runs of white space count as one space. A value must
    start and end at a word boundary. Longer values are placed first, each at
    its first free position, so spans never overlap.
    """
    spans: list[Span] = []
    lost: list[str] = []
    for field, value in sorted(values.items(), key=lambda item: (-len(item[1].strip()), item[0])):
        words = value.split()
        pattern = r"\s+".join(map(re.escape, words))
        places = re.finditer(rf"(?<!\w){pattern}(?!\w)", text, re.IGNORECASE) if words else iter(())
        free = next((m for m in places if all(m.end() <= s.start or m.start() >= s.end for s in spans)), None)
        if free is None:
            lost.append(field)
        else:
            spans.append(Span(field, free.start(), free.end()))
    return sorted(spans, key=lambda s: s.start), sorted(lost)


def _shape(word: str) -> str:
    """Runs of one kind of character collapse: ``McDonald's`` is ``AaAa'a``, ``2017`` is ``9``."""
    kinds = ["9" if c.isdigit() else "A" if c.isupper() else "a" if c.isalpha() else c for c in word]
    return "".join(c for c, before in zip(kinds, ["", *kinds]) if c != before)


def _features(words: Sequence[str], i: int) -> list[str]:
    low = [w.lower() for w in words[max(0, i - 2): i + 3]]
    at = i - max(0, i - 2)
    near = lambda k: low[at + k] if 0 <= at + k < len(low) else _START  # noqa: E731
    word = near(0)
    return [
        "bias", "w=" + word, "s3=" + word[-3:], "p3=" + word[:3], "shape=" + _shape(words[i]),
        "w-1=" + near(-1), "w+1=" + near(1), "w-2=" + near(-2), "w+2=" + near(2),
        "w-1w=" + near(-1) + "|" + word, "ww+1=" + word + "|" + near(1), "first" if i == 0 else "later",
    ]


class SpanTagger:
    """Fit on texts with known spans, then predict spans in new text."""

    def __init__(self, epochs: int = 8, seed: int = 0) -> None:
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        self.epochs, self.seed = epochs, seed
        self.labels: list[str] = []
        self._weights: dict[str, dict[str, float]] = {}

    def fit(self, examples: Sequence[tuple[str, Sequence[Span]]]) -> "SpanTagger":
        if not examples:
            raise ValueError("examples must not be empty")
        rows = []
        for text, spans in examples:
            words = [(m.group(), m.start(), m.end()) for m in _WORD.finditer(text)]
            tags = ["O"] * len(words)
            for span in spans:
                inside = [k for k, (_, a, b) in enumerate(words) if a < span.end and b > span.start]
                for order, k in enumerate(inside):
                    tags[k] = ("I-" if order else "B-") + span.field
            if words:
                plain = [w for w, _, _ in words]
                rows.append(([_features(plain, i) for i in range(len(plain))], tags))
        self.labels = ["O"] + sorted({t for _, tags in rows for t in tags} - {"O"})
        weights: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        totals: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        rng, step = random.Random(self.seed), 0
        for _ in range(self.epochs):
            rng.shuffle(rows)
            for features, gold in rows:
                step += 1
                guess = self._decode(features, weights)
                if guess == gold:
                    continue
                for tags, sign in ((gold, 1.0), (guess, -1.0)):
                    previous = _START
                    for found, tag in zip(features, tags):
                        for name in (*found, "prev=" + previous):
                            weights[name][tag] += sign
                            totals[name][tag] += sign * step
                        previous = tag
        self._weights = {
            name: kept for name, row in weights.items()
            if (kept := {t: v for t, w in row.items() if abs(v := w - totals[name][t] / (step + 1)) > 1e-9})
        }
        return self

    def _decode(self, features: Sequence[Sequence[str]], weights: Mapping[str, Mapping[str, float]]) -> list[str]:
        empty: dict[str, float] = {}
        labels = self.labels
        moves = {p: weights.get("prev=" + p, empty) for p in (_START, *labels)}
        best: dict[str, float] = {_START: 0.0}
        back: list[dict[str, str]] = []
        for found in features:
            rows = [row for name in found if (row := weights.get(name))]
            current, came = {}, {}
            for label in labels:
                # An inside label may only follow the same field.
                froms = [p for p in ("B-" + label[2:], label) if p in best] if label[0] == "I" else list(best)
                if not froms:
                    continue
                source = max(froms, key=lambda p: best[p] + moves[p].get(label, 0.0))
                current[label] = best[source] + moves[source].get(label, 0.0) + sum(r.get(label, 0.0) for r in rows)
                came[label] = source
            best = current
            back.append(came)
        tags = [max(best, key=lambda label: best[label])]
        for came in reversed(back[1:]):
            tags.append(came[tags[-1]])
        return tags[::-1]

    def predict(self, text: str) -> list[Span]:
        if not self.labels:
            raise RuntimeError("fit must be called before predict")
        words = [(m.group(), m.start(), m.end()) for m in _WORD.finditer(text)]
        if not words:
            return []
        plain = [w for w, _, _ in words]
        spans: list[Span] = []
        for tag, (_, start, end) in zip(self._decode([_features(plain, i) for i in range(len(plain))], self._weights), words):
            if tag[0] == "B":
                spans.append(Span(tag[2:], start, end))
            elif tag[0] == "I":
                spans[-1] = spans[-1]._replace(end=end)
        return spans

    def margin(self, text: str) -> float:
        """How far ahead the best marking is; 0 is a tie. The scale depends on the training data.

        For each word: the score of the best marking minus the best one that
        labels that word differently (max-marginals). The smallest is returned.
        """
        if not self.labels:
            raise RuntimeError("fit must be called before margin")
        words = [m.group() for m in _WORD.finditer(text)]
        if not words:
            return 0.0
        empty: dict[str, float] = {}
        moves = {p: self._weights.get("prev=" + p, empty) for p in (_START, *self.labels)}
        allowed = {n: [p for p in self.labels if n[0] != "I" or p[1:] == n[1:] and p[0] in "BI"] for n in self.labels}
        local = []
        for i in range(len(words)):
            rows = [row for name in _features(words, i) if (row := self._weights.get(name))]
            local.append({label: sum(r.get(label, 0.0) for r in rows) for label in self.labels})
        never = float("-inf")
        ahead = [{n: never if n[0] == "I" else moves[_START].get(n, 0.0) + local[0][n] for n in self.labels}]
        for scores in local[1:]:
            last = ahead[-1]
            ahead.append({n: scores[n] + max((last[p] + moves[p].get(n, 0.0) for p in allowed[n]), default=never) for n in self.labels})
        behind = [{n: 0.0 for n in self.labels}]
        for scores in reversed(local[1:]):
            following = behind[-1]
            behind.append({p: max(moves[p].get(n, 0.0) + scores[n] + following[n] for n in self.labels if p in allowed[n]) for p in self.labels})
        behind.reverse()
        gaps = []
        for before, after in zip(ahead, behind):
            totals = sorted((before[n] + after[n] for n in self.labels), reverse=True)
            gaps.append(totals[0] - totals[1] if len(totals) > 1 else 0.0)
        return min(gaps)

    def state(self) -> dict[str, object]:
        """Everything ``predict`` needs, ready for JSON."""
        return {"labels": self.labels, "weights": {n: {t: round(v, 4) for t, v in row.items()} for n, row in self._weights.items()}}

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "SpanTagger":
        model = cls()
        model.labels, model._weights = list(state["labels"]), {n: dict(row) for n, row in state["weights"].items()}
        return model

    @property
    def parameters(self) -> int:
        return sum(map(len, self._weights.values()))
