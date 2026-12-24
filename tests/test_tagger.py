import pytest

from tinyai.tagger import Span, SpanTagger, _shape

CITIES = ["Leeds", "York", "Bath", "New York", "Truro"]
TIMES = ["today", "at noon", "tomorrow"]


def example(city: str, time: str) -> tuple[str, list[Span]]:
    text = f"weather in {city} {time}"
    return text, [Span("city", 11, 11 + len(city)), Span("time", 12 + len(city), len(text))]


EXAMPLES = [example(c, t) for c in CITIES for t in TIMES]


def test_learns_and_returns_slices_of_the_input() -> None:
    model = SpanTagger().fit(EXAMPLES)
    text = "weather in Derby at noon"
    assert {s.field: text[s.start:s.end] for s in model.predict(text)} == {"city": "Derby", "time": "at noon"}


def test_is_deterministic() -> None:
    first, second = SpanTagger(seed=3).fit(EXAMPLES), SpanTagger(seed=3).fit(EXAMPLES)
    assert first._weights == second._weights and first.parameters > 0


def test_spans_are_in_order_and_do_not_overlap() -> None:
    spans = SpanTagger().fit(EXAMPLES).predict("New York today York tomorrow Bath at noon")
    assert all(a.end <= b.start for a, b in zip(spans, spans[1:]))


def test_empty_text_has_no_spans() -> None:
    assert SpanTagger().fit(EXAMPLES).predict("  ") == []


def test_shape() -> None:
    assert _shape("McDonald's") == "AaAa'a" and _shape("2017") == "9"


def test_refuses_misuse() -> None:
    with pytest.raises(ValueError):
        SpanTagger().fit([])
    with pytest.raises(ValueError):
        SpanTagger(epochs=0)
    with pytest.raises(RuntimeError):
        SpanTagger().predict("x")


def test_margin_matches_trying_every_marking() -> None:
    from itertools import product

    from tinyai.tagger import _WORD, _features
    model = SpanTagger(epochs=2).fit(EXAMPLES)
    for text in ("weather in Derby at noon", "York today", "in in in"):
        words = [m.group() for m in _WORD.finditer(text)]
        scored = []
        for tags in product(model.labels, repeat=len(words)):
            before = ("<s>", *tags)
            if any(t[0] == "I" and p not in ("B-" + t[2:], t) for p, t in zip(before, tags)):
                continue
            total = sum(
                model._weights.get(name, {}).get(tag, 0.0)
                for i, tag in enumerate(tags) for name in (*_features(words, i), "prev=" + before[i])
            )
            scored.append((total, tags))
        best, chosen = max(scored)
        expected = min(best - max(s for s, tags in scored if tags[i] != chosen[i]) for i in range(len(words)))
        assert model.margin(text) == pytest.approx(expected)
