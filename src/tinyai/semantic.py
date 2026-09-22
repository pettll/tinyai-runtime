"""Semantic (intent) predictors behind one small, explicit interface.

Step 3c of the project. The research question is **not** the algorithm: a
multinomial naive Bayes bag-of-words classifier with additive (Lidstone)
smoothing is an established technique, older than this project by decades, and
nothing here claims novelty for it. What is under test is whether the same
``predict`` shape used for byte prediction in Steps 1, 2 and 2b can also carry a
semantic prediction task, so that a second predictor family can later be swapped
in behind it without the benchmark driver changing.

The interface is deliberately narrow:

    predictor.fit(examples, labels)      -> self
    predictor.predict(text)              -> tinyai.decision.DecisionResult

``DecisionResult.probabilities`` is a dict over **every** label passed to
``fit``, normalised to sum to 1, so macro-F1 and calibration signals can be
computed from the result alone.

Why naive Bayes for the first family:

- it fits the project's existing additive-smoothing style (see ``tinyai.ngram``,
  which uses the same ``(count + alpha) / (total + alpha * size)`` estimator);
- it is CPU-first and stdlib-only, with no gradient descent, no embedding table
  and no network access, so it cannot become an LLM wrapper by accident;
- it produces a full normalised distribution over all classes as a by-product,
  which the interface requires, rather than a single label or a margin;
- it has exactly one tunable (the smoothing alpha), which keeps the
  "validation selects every tunable, test is touched once" discipline cheap;
- its stored state is explicit and countable: distinct ``(word, label)`` counts.

Deliberately *not* used: the character-trigram-plus-word overlap scheme in
``tinyai.decision.DecisionModel``. That model scores the text against the label
*strings* rather than against training data, which produced a misleading result
on the README example, and it is kept only as the original reference baseline.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
import sys
from typing import Any, Iterable, Sequence

from .datasets import IntentExample
from .decision import DecisionResult

#: Simple word tokeniser: lower-case, runs of ASCII letters and digits.
#: No character n-grams, no stemming, no stop-word list, no sub-word units.
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenise(text: str) -> list[str]:
    """Lower-case the text and return its word tokens, in order.

    Deterministic and stdlib only. Repeated tokens are kept, because the
    multinomial model counts them.
    """
    return TOKEN_PATTERN.findall(text.lower())


def _numpy() -> Any:
    try:
        import numpy
    except ImportError:
        return None
    return numpy


class BagOfWordsNaiveBayes:
    """Multinomial naive Bayes over word counts, with additive smoothing.

    Established technique, used here as a baseline and as the first
    implementation of the Step 3 predictor interface. See the module docstring.

    The class-conditional word probability is the same additive (Lidstone)
    estimator used by ``tinyai.ngram.ConditionalCounts``::

        P(w | c) = (count(w, c) + alpha) / (total(c) + alpha * |V|)

    where ``|V|`` is the training vocabulary size. The class prior is the
    empirical training frequency. The score of a label for a text is

        log P(c) + sum over tokens t of  n(t) * log P(t | c)

    and the reported probabilities are the softmax of those scores, which is
    exactly the normalised posterior. Tokens that are not in the training
    vocabulary are skipped (they contribute the same constant to every label
    only if they are smoothed against ``|V| + 1``; skipping them is the ordinary
    choice and is stated here rather than hidden).

    Ties in the top-1 choice are broken towards the lexicographically smallest
    label, so ``predict`` is deterministic.

    Backends. The pure-Python path is the reference. ``use_numpy=True`` builds a
    dense ``(labels, vocabulary)`` matrix of log-probabilities and scores a
    query with one gather and one matrix-vector product. The two paths agree to
    floating-point tolerance, not bit-for-bit, because they sum in different
    orders; ``tests/test_semantic.py`` checks this on a tiny input. numpy stays
    an optional dependency (the ``experiments`` extra), never a core one.
    """

    def __init__(self, *, alpha: float = 1.0, use_numpy: bool = False) -> None:
        if alpha <= 0.0:
            raise ValueError("alpha must be > 0")
        if use_numpy and _numpy() is None:
            raise ValueError("use_numpy requires numpy, which is not importable")
        self.alpha = alpha
        self.use_numpy = use_numpy
        self._fitted = False
        self._labels: tuple[str, ...] = ()
        self._vocabulary: dict[str, int] = {}
        self._log_prior: list[float] = []
        # counts[label_index][word_index] -> training count, sparse.
        self._counts: list[dict[int, int]] = []
        self._label_totals: list[int] = []
        self._training_examples = 0
        self._log_likelihood: Any = None  # numpy backend only

    # -- introspection ------------------------------------------------------

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def labels(self) -> tuple[str, ...]:
        return self._labels

    @property
    def vocabulary_size(self) -> int:
        return len(self._vocabulary)

    @property
    def training_examples(self) -> int:
        return self._training_examples

    @property
    def stored_entries(self) -> int:
        """Distinct ``(word, label)`` pairs with a non-zero training count."""
        return sum(len(row) for row in self._counts)

    @property
    def dense_parameter_count(self) -> int:
        """``vocabulary size x labels``: the dense table the model stands for."""
        return len(self._vocabulary) * len(self._labels)

    def size_bytes(self) -> int:
        """Bytes of stored state: the vocabulary and the sparse counts.

        Measured with ``sys.getsizeof`` on the stored containers and the
        vocabulary strings, in the same spirit as
        ``tinyai.ngram.ConditionalCounts.size_bytes``. It is an in-memory
        measurement, not a serialised size, and it is reported for the sparse
        state so that it does not depend on which backend is active.
        """
        if not self._fitted:
            return 0
        total = sys.getsizeof(self._vocabulary)
        total += sum(sys.getsizeof(word) for word in self._vocabulary)
        total += sys.getsizeof(self._counts)
        total += sum(sys.getsizeof(row) for row in self._counts)
        total += sys.getsizeof(self._label_totals)
        total += sys.getsizeof(self._log_prior)
        total += sum(sys.getsizeof(label) for label in self._labels)
        return total

    def dense_matrix_bytes(self) -> int:
        """Bytes of the dense numpy log-probability matrix, 0 if not built."""
        if self._log_likelihood is None:
            return 0
        return int(self._log_likelihood.nbytes)

    # -- fitting ------------------------------------------------------------

    def fit(
        self, examples: Sequence[IntentExample], labels: Sequence[str]
    ) -> "BagOfWordsNaiveBayes":
        """Fit vocabulary, class priors and class-conditional word counts.

        ``labels`` is the complete label space the predictor must report over,
        so ``predict`` returns a distribution over exactly these labels even
        when the caller only cares about the top one.

        Raises ``ValueError`` when:

        - ``examples`` is empty (nothing to estimate a prior from);
        - ``labels`` is empty or contains duplicates;
        - an example carries a label that is not in ``labels``;
        - a label in ``labels`` has no training example. A class with zero
          examples has a zero empirical prior, and reporting a label that the
          model can never choose would make the distribution misleading, so it
          is refused rather than silently smoothed into existence.
        """
        if not labels:
            raise ValueError("labels must not be empty")
        if len(set(labels)) != len(labels):
            raise ValueError("labels must be unique")
        if not examples:
            raise ValueError("cannot fit on an empty training set")

        ordered_labels = tuple(labels)
        label_index = {label: index for index, label in enumerate(ordered_labels)}
        vocabulary: dict[str, int] = {}
        counts: list[dict[int, int]] = [{} for _ in ordered_labels]
        label_totals = [0] * len(ordered_labels)
        label_documents = [0] * len(ordered_labels)

        for example in examples:
            index = label_index.get(example.intent)
            if index is None:
                raise ValueError(
                    f"training example has label {example.intent!r}, which is not "
                    f"in the declared label space"
                )
            label_documents[index] += 1
            row = counts[index]
            for token in tokenise(example.text):
                word_index = vocabulary.get(token)
                if word_index is None:
                    word_index = len(vocabulary)
                    vocabulary[token] = word_index
                row[word_index] = row.get(word_index, 0) + 1
                label_totals[index] += 1

        empty = [
            label
            for label, documents in zip(ordered_labels, label_documents)
            if documents == 0
        ]
        if empty:
            raise ValueError(
                f"these labels have no training example: {sorted(empty)}; "
                f"fit refuses a label it could never predict"
            )

        total_documents = sum(label_documents)
        self._labels = ordered_labels
        self._vocabulary = vocabulary
        self._counts = counts
        self._label_totals = label_totals
        self._log_prior = [
            math.log(documents / total_documents) for documents in label_documents
        ]
        self._training_examples = total_documents
        self._fitted = True
        self._log_likelihood = None
        if self.use_numpy:
            self._build_dense()
        return self

    def _build_dense(self) -> None:
        np = _numpy()
        rows = len(self._labels)
        columns = max(len(self._vocabulary), 1)
        denominators = [
            total + self.alpha * len(self._vocabulary) for total in self._label_totals
        ]
        matrix = np.empty((rows, columns), dtype=np.float64)
        for index in range(rows):
            matrix[index, :] = math.log(self.alpha / denominators[index])
            row = self._counts[index]
            if row:
                word_indices = np.fromiter(row.keys(), dtype=np.int64, count=len(row))
                word_counts = np.fromiter(row.values(), dtype=np.float64, count=len(row))
                matrix[index, word_indices] = np.log(
                    (word_counts + self.alpha) / denominators[index]
                )
        self._log_likelihood = matrix

    # -- prediction ---------------------------------------------------------

    def predict(self, text: str) -> DecisionResult:
        """Posterior over every fitted label for one text.

        A text with characters but no word tokens (for example ``"???"``)
        returns the class prior, which is the correct posterior for an empty
        bag of words. An empty or whitespace-only text is refused, matching
        ``tinyai.decision.DecisionModel``.
        """
        self._require_fitted()
        if not text or not text.strip():
            raise ValueError("text must not be empty")
        scores = self._scores(tokenise(text))
        probabilities = _softmax(self._labels, scores)
        choice = min(
            self._labels, key=lambda label: (-probabilities[label], label)
        )
        return DecisionResult(choice, probabilities)

    def _scores(self, tokens: Sequence[str]) -> list[float]:
        indices: list[int] = []
        multiplicities: list[int] = []
        seen: dict[int, int] = {}
        for token in tokens:
            word_index = self._vocabulary.get(token)
            if word_index is None:
                continue
            if word_index in seen:
                multiplicities[seen[word_index]] += 1
            else:
                seen[word_index] = len(indices)
                indices.append(word_index)
                multiplicities.append(1)
        if self.use_numpy:
            return self._scores_numpy(indices, multiplicities)
        return self._scores_python(indices, multiplicities)

    def _scores_python(
        self, indices: Sequence[int], multiplicities: Sequence[int]
    ) -> list[float]:
        vocabulary_size = len(self._vocabulary)
        scores = []
        for label_index in range(len(self._labels)):
            row = self._counts[label_index]
            denominator = self._label_totals[label_index] + self.alpha * vocabulary_size
            score = self._log_prior[label_index]
            for word_index, multiplicity in zip(indices, multiplicities):
                probability = (row.get(word_index, 0) + self.alpha) / denominator
                score += multiplicity * math.log(probability)
            scores.append(score)
        return scores

    def _scores_numpy(
        self, indices: Sequence[int], multiplicities: Sequence[int]
    ) -> list[float]:
        np = _numpy()
        prior = np.asarray(self._log_prior, dtype=np.float64)
        if not indices:
            return [float(value) for value in prior]
        columns = np.asarray(indices, dtype=np.int64)
        weights = np.asarray(multiplicities, dtype=np.float64)
        scores = prior + self._log_likelihood[:, columns] @ weights
        return [float(value) for value in scores]

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise ValueError(
                "predictor has not been fitted; call fit(examples, labels) first"
            )


def _softmax(labels: Sequence[str], scores: Sequence[float]) -> dict[str, float]:
    """Numerically stable softmax returning a dict that sums to 1."""
    maximum = max(scores)
    exponentials = [math.exp(score - maximum) for score in scores]
    total = sum(exponentials)
    return {
        label: value / total for label, value in zip(labels, exponentials)
    }


# -- metrics ----------------------------------------------------------------


def accuracy(true_labels: Sequence[str], predicted_labels: Sequence[str]) -> float:
    """Fraction of predictions that match the true label."""
    if len(true_labels) != len(predicted_labels):
        raise ValueError("true_labels and predicted_labels must have the same length")
    if not true_labels:
        raise ValueError("cannot compute accuracy on an empty sequence")
    correct = sum(1 for a, b in zip(true_labels, predicted_labels) if a == b)
    return correct / len(true_labels)


def macro_f1(
    true_labels: Sequence[str],
    predicted_labels: Sequence[str],
    labels: Iterable[str],
) -> float:
    """Unweighted mean of the per-label F1 scores over ``labels``.

    For each label, with TP true positives, FP false positives and FN false
    negatives::

        precision = TP / (TP + FP)      0 when TP + FP == 0
        recall    = TP / (TP + FN)      0 when TP + FN == 0
        F1        = 2 * precision * recall / (precision + recall)
                                        0 when precision + recall == 0

    The convention for an undefined precision or recall (zero denominator) is
    to score it 0, which is the ``zero_division=0`` convention. Every label in
    ``labels`` contributes to the mean, including labels that never appear in
    either sequence, so a model that ignores a class is penalised for it.
    """
    if len(true_labels) != len(predicted_labels):
        raise ValueError("true_labels and predicted_labels must have the same length")
    ordered = list(labels)
    if not ordered:
        raise ValueError("labels must not be empty")
    if len(set(ordered)) != len(ordered):
        raise ValueError("labels must be unique")

    true_positives = dict.fromkeys(ordered, 0)
    predicted_counts = dict.fromkeys(ordered, 0)
    actual_counts = dict.fromkeys(ordered, 0)
    for true_label, predicted_label in zip(true_labels, predicted_labels):
        if true_label in actual_counts:
            actual_counts[true_label] += 1
        if predicted_label in predicted_counts:
            predicted_counts[predicted_label] += 1
        if true_label == predicted_label and true_label in true_positives:
            true_positives[true_label] += 1

    total = 0.0
    for label in ordered:
        tp = true_positives[label]
        precision = tp / predicted_counts[label] if predicted_counts[label] else 0.0
        recall = tp / actual_counts[label] if actual_counts[label] else 0.0
        if precision + recall == 0.0:
            continue
        total += 2.0 * precision * recall / (precision + recall)
    return total / len(ordered)


@dataclass(frozen=True)
class ConfidenceSummary:
    """A proportionate calibration signal, not a calibration curve.

    Mean top-1 probability on correct predictions against incorrect ones. A
    well-separated pair means the confidence carries usable information about
    correctness; it says nothing about whether the absolute value matches the
    empirical accuracy, which would need a reliability diagram or an expected
    calibration error and is deliberately out of scope here.
    """

    mean_confidence_correct: float | None
    mean_confidence_incorrect: float | None
    correct: int
    incorrect: int

    @property
    def separation(self) -> float | None:
        if self.mean_confidence_correct is None or self.mean_confidence_incorrect is None:
            return None
        return self.mean_confidence_correct - self.mean_confidence_incorrect


def confidence_summary(
    true_labels: Sequence[str], results: Sequence[DecisionResult]
) -> ConfidenceSummary:
    if len(true_labels) != len(results):
        raise ValueError("true_labels and results must have the same length")
    correct_values = [
        result.confidence
        for true_label, result in zip(true_labels, results)
        if result.choice == true_label
    ]
    incorrect_values = [
        result.confidence
        for true_label, result in zip(true_labels, results)
        if result.choice != true_label
    ]
    return ConfidenceSummary(
        mean_confidence_correct=(
            sum(correct_values) / len(correct_values) if correct_values else None
        ),
        mean_confidence_incorrect=(
            sum(incorrect_values) / len(incorrect_values) if incorrect_values else None
        ),
        correct=len(correct_values),
        incorrect=len(incorrect_values),
    )
