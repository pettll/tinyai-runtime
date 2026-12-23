import pytest

from tinyai.normalise import NoisyChannelSpeller, collapse_whitespace, edits1

TEXTS = ["pay my credit card bill", "my card was charged twice", "book a car", "pay the bill"]


def fitted(**kwargs: object) -> NoisyChannelSpeller:
    return NoisyChannelSpeller(**kwargs).fit(TEXTS)  # type: ignore[arg-type]


def test_collapse_whitespace() -> None:
    assert collapse_whitespace("  a \n\t b  ") == "a b"


def test_edits1_covers_each_operation() -> None:
    edits = edits1("card")
    assert {"crad", "car", "cards", "cord"} <= edits
    assert "card" not in edits
    assert "" not in edits1("a")


def test_corrects_unseen_words_and_keeps_the_rest() -> None:
    assert fitted().correct("Pay my crdit crad, 2 times!") == "Pay my credit card, 2 times!"


def test_covered_and_short_and_hopeless_words_are_untouched() -> None:
    speller = fitted()
    for word in ("card", "xy", "zzzzzz"):
        assert speller.predict(word).probabilities == {word: 1.0}


def test_context_decides_between_candidates() -> None:
    # "carx" is one edit from both "card" and "car".
    speller = fitted(context_weight=0.9)
    assert speller.predict("carx", "credit").choice == "card"
    assert speller.predict("carx", "a").choice == "car"


def test_distribution_is_normalised_and_deterministic() -> None:
    first = fitted().predict("carx", "my")
    assert sum(first.probabilities.values()) == pytest.approx(1.0)
    assert len(first.probabilities) > 1
    assert first == fitted().predict("carx", "my")


def test_min_count_filters_candidates() -> None:
    assert fitted(min_count=2).predict("bok").choice == "bok"
    assert fitted(min_count=1).predict("bok").choice == "book"


def test_lexicon_protects_correct_unseen_words() -> None:
    assert fitted().correct("cars") == "card"
    assert fitted(lexicon=frozenset({"cars"})).correct("cars") == "cars"


def test_min_confidence_keeps_uncertain_words() -> None:
    assert fitted().correct("my carx") != "my carx"
    assert fitted(min_confidence=0.999).correct("my carx") == "my carx"


def test_validation() -> None:
    for kwargs in ({"min_confidence": 1.1}, {"context_weight": 1.0}, {"min_count": 0}, {"min_length": 0}):
        with pytest.raises(ValueError):
            NoisyChannelSpeller(**kwargs)
    with pytest.raises(ValueError):
        NoisyChannelSpeller().fit(["123"])
    with pytest.raises(ValueError):
        NoisyChannelSpeller().predict("word")
    with pytest.raises(ValueError):
        fitted().predict("")
