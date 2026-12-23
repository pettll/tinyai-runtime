"""Input normalisation: repair or compact text before a downstream predictor.

Step 5 of the project. Nothing here is a new algorithm. ``NoisyChannelSpeller``
is the textbook noisy-channel spelling corrector (edit-distance-1 candidates,
a count-based language model, a constant error model). It is used because it is
a third predictor, ``P(intended word | typed word, previous word)``, that is
sequence-aware and whose label space differs on every call.

The gate is a coverage query, the cheap signal Step 2b recommended: a word seen
in training is never touched, so candidates are generated for unseen words only.
"""
from __future__ import annotations

import re
from typing import Iterable

from .decision import DecisionResult

ALPHABET = "abcdefghijklmnopqrstuvwxyz"
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
_SPACE = re.compile(r"\s+")


def collapse_whitespace(text: str) -> str:
    """Replace every run of whitespace with one space and strip the ends."""
    return _SPACE.sub(" ", text).strip()


def edits1(word: str) -> set[str]:
    """Every string one delete, transpose, replace or insert from ``word``."""
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    out = {a + b[1:] for a, b in splits if b}
    out |= {a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1}
    out |= {a + c + b[1:] for a, b in splits if b for c in ALPHABET}
    out |= {a + c + b for a, b in splits for c in ALPHABET}
    out.discard(word)
    out.discard("")
    return out


class NoisyChannelSpeller:
    """Noisy-channel corrector with interpolated bigram and unigram counts.

    ``context_weight`` is the bigram share of the language model and
    ``min_count`` the training count a candidate needs to be proposed.
    ``lexicon`` holds extra lower-case words that are correct and never changed.
    ``min_confidence`` is the "keep" option: ``correct`` leaves a word alone when
    the best candidate's probability is below it.
    """

    def __init__(
        self, *, context_weight: float = 0.5, min_count: int = 1, min_length: int = 3,
        lexicon: frozenset[str] = frozenset(), min_confidence: float = 0.0,
    ) -> None:
        if not 0.0 <= context_weight < 1.0:
            raise ValueError("context_weight must be in [0, 1)")
        if min_count < 1:
            raise ValueError("min_count must be >= 1")
        if min_length < 1:
            raise ValueError("min_length must be >= 1")
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")
        self.lexicon = lexicon
        self.min_confidence = min_confidence
        self.context_weight = context_weight
        self.min_count = min_count
        self.min_length = min_length
        self._unigrams: dict[str, int] = {}
        self._bigrams: dict[tuple[str, str], int] = {}
        self._total = 0

    @property
    def vocabulary_size(self) -> int:
        return len(self._unigrams)

    @property
    def stored_entries(self) -> int:
        """Stored counts: distinct words plus distinct word pairs."""
        return len(self._unigrams) + len(self._bigrams)

    def fit(self, texts: Iterable[str]) -> "NoisyChannelSpeller":
        unigrams: dict[str, int] = {}
        bigrams: dict[tuple[str, str], int] = {}
        for text in texts:
            previous = ""
            for match in _WORD.finditer(text.lower()):
                word = match.group()
                unigrams[word] = unigrams.get(word, 0) + 1
                pair = (previous, word)
                bigrams[pair] = bigrams.get(pair, 0) + 1
                previous = word
        if not unigrams:
            raise ValueError("cannot fit on texts without words")
        self._unigrams, self._bigrams = unigrams, bigrams
        self._total = sum(unigrams.values())
        return self

    def covers(self, word: str) -> bool:
        """Free gate signal: is this word known, from training or the lexicon?"""
        return word.lower() in self._unigrams or word.lower() in self.lexicon

    def predict(self, word: str, previous: str = "") -> DecisionResult:
        """Distribution over intended words. An uncorrectable word maps to itself."""
        if not self._unigrams:
            raise ValueError("speller has not been fitted; call fit(texts) first")
        if not word:
            raise ValueError("word must not be empty")
        lowered = word.lower()
        if self.covers(lowered) or len(lowered) < self.min_length:
            return DecisionResult(lowered, {lowered: 1.0})
        scores = {
            candidate: self._language_model(candidate, previous.lower())
            for candidate in sorted(edits1(lowered))
            if self._unigrams.get(candidate, 0) >= self.min_count
        }
        if not scores:
            return DecisionResult(lowered, {lowered: 1.0})
        total = sum(scores.values())
        probabilities = {key: value / total for key, value in scores.items()}
        choice = min(probabilities, key=lambda key: (-probabilities[key], key))
        return DecisionResult(choice, probabilities)

    def _language_model(self, word: str, previous: str) -> float:
        unigram = self._unigrams[word] / self._total
        pair = self._bigrams.get((previous, word), 0)
        bigram = pair / self._unigrams[previous] if previous in self._unigrams else 0.0
        return self.context_weight * bigram + (1.0 - self.context_weight) * unigram

    def correct(self, text: str) -> str:
        """Correct unseen words left to right; leave everything else untouched."""
        previous = ""

        def replace(match: re.Match[str]) -> str:
            nonlocal previous
            word = match.group()
            result = self.predict(word, previous)
            fixed = result.choice if result.confidence >= self.min_confidence else word.lower()
            previous = fixed
            if fixed == word.lower():
                return word
            return fixed.capitalize() if word[0].isupper() else fixed

        return _WORD.sub(replace, text)
