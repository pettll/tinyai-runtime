"""Semantic (intent) predictors behind one small, explicit interface.

Steps 3c and 3d of the project. The research question is **not** the algorithm.
Both families here are established techniques, older than this project by
decades, and nothing in this module claims novelty for either of them:

- ``BagOfWordsNaiveBayes`` (Step 3c): multinomial naive Bayes over word counts
  with additive (Lidstone) smoothing. Generative, one counting pass, sparse
  integer state, one smoothing constant.
- ``BagOfWordsSoftmaxRegression`` (Step 3d): multinomial (softmax) logistic
  regression over the *same* word counts, trained discriminatively by
  full-batch gradient descent. Iterative optimisation, a convergence test,
  dense real-valued weights, an L2 penalty.

They share the feature representation (``tokenise``, a bag of word counts, a
train-only vocabulary) precisely so that any quality difference between them
reflects the algorithm rather than the tokenisation. They share nothing else.
What is under test is whether the same ``predict`` shape used for byte
prediction in Steps 1, 2 and 2b carries a semantic prediction task, and whether
it survives a second predictor family working on a genuinely different
principle without the benchmark driver changing.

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

    # -- saving -------------------------------------------------------------

    def state(self) -> dict[str, Any]:
        """Everything ``predict`` needs, ready for JSON."""
        self._require_fitted()
        return {
            "alpha": self.alpha, "labels": list(self._labels), "vocabulary": list(self._vocabulary),
            "log_prior": self._log_prior, "examples": self._training_examples,
            "counts": [[list(row), list(row.values())] for row in self._counts],
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "BagOfWordsNaiveBayes":
        model = cls(alpha=state["alpha"])
        model._labels = tuple(state["labels"])
        model._vocabulary = {word: index for index, word in enumerate(state["vocabulary"])}
        model._log_prior = list(state["log_prior"])
        model._counts = [dict(zip(words, counts)) for words, counts in state["counts"]]
        model._label_totals = [sum(row.values()) for row in model._counts]
        model._training_examples = state["examples"]
        model._fitted = True
        return model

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


class BagOfWordsSoftmaxRegression:
    """Multinomial logistic regression over the same word counts, trained by
    full-batch gradient descent.

    Step 3d's second predictor family. Established technique, stated plainly:
    softmax (multinomial logistic) regression is decades old and nothing here
    claims novelty for it. What is under test is whether the
    ``fit(examples, labels)`` / ``predict(text) -> DecisionResult`` interface
    built in 3c around a *generative count table* also carries a
    *discriminatively trained, iteratively optimised* model without changing.

    Why this family rather than a second count model. ``BagOfWordsNaiveBayes``
    estimates ``P(w | c)`` by counting, in a single pass, with one closed-form
    smoothing constant. This class never estimates ``P(w | c)`` at all. It holds
    a dense weight matrix and an intercept, and moves them down the gradient of
    a regularised cross-entropy objective over many passes, stopping on a
    convergence test. The training loop, the stored state (dense real-valued
    weights rather than sparse integer counts), the tunable (an L2 penalty
    rather than a smoothing constant) and the failure modes (non-convergence,
    step size) are all a different shape. That difference is the point: it is
    what puts the interface under real strain.

    Feature representation is deliberately **identical** to the naive Bayes
    baseline: ``tokenise`` unchanged, a bag of word counts, vocabulary built
    from the training split only, out-of-vocabulary tokens at prediction time
    skipped. No TF-IDF, no n-grams, no sub-word units, no row normalisation. Any
    quality difference between the two families therefore reflects the
    algorithm, not the tokenisation.

    Model::

        scores(x) = W^T x + b                 W is (vocabulary, labels)
        P(c | x)  = softmax(scores(x))_c

    Objective, minimised over ``W`` and ``b``::

        J = mean over training examples of -log P(true label | x)
            + (l2 / 2) * sum of squared entries of W

    The intercept ``b`` is not regularised, which is the ordinary convention.
    The gradients are ``(1/n) X^T (P - Y) + l2 * W`` and ``(1/n) sum(P - Y)``.

    Determinism. There is no randomness anywhere in this class:

    - ``W`` and ``b`` are initialised to **zeros**, not to random values;
    - training is **full batch**, so there is no shuffling and no mini-batch
      order to depend on;
    - the step size, the momentum coefficient and the iteration cap are fixed
      constants, not sampled;
    - the stopping rule is a deterministic test on the objective.

    No seed is needed because nothing consumes one. The remaining source of
    run-to-run variation is floating-point summation order inside BLAS, which
    `experiments/semantic_benchmark.py` reruns check empirically rather than
    assuming away.

    Heavy-ball momentum is used (``momentum``, default 0.9). It is a fixed
    constant chosen once against **training loss only**, never against
    validation or test accuracy; the single tunable selected on validation is
    ``l2``. Momentum means the objective is not guaranteed to fall at every
    single iteration, so ``loss_history`` is exposed and tested for an overall
    decrease and for convergence, not for strict monotonicity.

    The stopping rule therefore tests for **non-improvement**, not for a small
    improvement: training stops when ``previous_loss - loss`` falls to or below
    ``tolerance * max(abs(previous_loss), 1.0)``, which includes the case where
    momentum has overshot and the objective has ticked back up. On a tiny
    separable fixture this is exactly what ends training, and
    ``tests/test_semantic.py`` asserts that behaviour rather than a monotonicity
    the optimiser does not promise.

    Dependency. Unlike ``BagOfWordsNaiveBayes``, this family **requires numpy**
    and has no pure-Python path. numpy is in the optional ``experiments``
    extra, never a core dependency, so this predictor is an experiments-only
    predictor and says so by raising a clear error when numpy is missing.

    Ties in the top-1 choice are broken towards the lexicographically smallest
    label, matching ``BagOfWordsNaiveBayes``.
    """

    def __init__(
        self,
        *,
        l2: float = 1e-5,
        learning_rate: float = 2.0,
        max_iterations: int = 300,
        tolerance: float = 1e-7,
        momentum: float = 0.9,
        use_numpy: bool = True,
    ) -> None:
        if l2 < 0.0:
            raise ValueError("l2 must be >= 0 (0 means no regularisation)")
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0")
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        if tolerance < 0.0:
            raise ValueError("tolerance must be >= 0")
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        if not use_numpy:
            raise ValueError(
                "BagOfWordsSoftmaxRegression has no pure-Python path; it requires "
                "numpy (the optional 'experiments' extra). Use "
                "BagOfWordsNaiveBayes for a stdlib-only predictor."
            )
        if _numpy() is None:
            raise ValueError(
                "BagOfWordsSoftmaxRegression requires numpy, which is not "
                "importable; install the optional 'experiments' extra"
            )
        self.l2 = l2
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.momentum = momentum
        self.use_numpy = True
        self._fitted = False
        self._labels: tuple[str, ...] = ()
        self._vocabulary: dict[str, int] = {}
        self._weights: Any = None  # (vocabulary, labels) float64
        self._intercept: Any = None  # (labels,) float64
        self._training_examples = 0
        self._loss_history: tuple[float, ...] = ()
        self._converged = False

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
    def loss_history(self) -> tuple[float, ...]:
        """Objective value at the start of every gradient step actually taken."""
        return self._loss_history

    @property
    def iterations_run(self) -> int:
        """Gradient steps actually taken, at most ``max_iterations``."""
        return len(self._loss_history)

    @property
    def converged(self) -> bool:
        """True when training stopped on the tolerance test, not on the cap."""
        return self._converged

    @property
    def stored_entries(self) -> int:
        """Every stored parameter, because this model is dense.

        Reported so the field means the same thing as it does for
        ``BagOfWordsNaiveBayes`` (parameters the model actually stores), while
        being honest that nothing here is sparse: it is
        ``vocabulary x labels`` weights plus one intercept per label, with no
        zero entries omitted, because gradient descent makes essentially every
        weight non-zero.
        """
        if not self._fitted:
            return 0
        return int(self._weights.size + self._intercept.size)

    @property
    def dense_parameter_count(self) -> int:
        """``vocabulary size x labels``, the same definition 3c used."""
        return len(self._vocabulary) * len(self._labels)

    def size_bytes(self) -> int:
        """Bytes of stored state: the dense weight matrix, intercept and vocabulary.

        Unlike the naive Bayes figure, which measures a *sparse* structure, this
        is a genuinely dense array and its size is exact (``ndarray.nbytes``)
        rather than approximate. The vocabulary strings and dict are added with
        ``sys.getsizeof``, the same way 3c measured them, so the two families'
        numbers are built from comparable parts. It is an in-memory
        measurement, not a serialised size.
        """
        if not self._fitted:
            return 0
        total = int(self._weights.nbytes) + int(self._intercept.nbytes)
        total += sys.getsizeof(self._vocabulary)
        total += sum(sys.getsizeof(word) for word in self._vocabulary)
        total += sum(sys.getsizeof(label) for label in self._labels)
        return total

    def dense_matrix_bytes(self) -> int:
        """Bytes of the dense weight matrix alone, 0 if not fitted."""
        if self._weights is None:
            return 0
        return int(self._weights.nbytes)

    # -- fitting ------------------------------------------------------------

    def fit(
        self, examples: Sequence[IntentExample], labels: Sequence[str]
    ) -> "BagOfWordsSoftmaxRegression":
        """Fit the weight matrix by full-batch gradient descent on train data.

        Raises ``ValueError`` on exactly the same input problems as
        ``BagOfWordsNaiveBayes.fit``: empty ``examples``, empty or duplicated
        ``labels``, an example whose label is outside the declared label space,
        or a declared label with no training example. The last one is refused
        for a slightly different reason than in naive Bayes (there is no
        empirical prior here), but the outcome is the same: a label the model
        has never seen a positive example of would be reported in the
        distribution while being effectively unreachable, so it is refused
        rather than smoothed into existence.
        """
        np = _numpy()
        if not labels:
            raise ValueError("labels must not be empty")
        if len(set(labels)) != len(labels):
            raise ValueError("labels must be unique")
        if not examples:
            raise ValueError("cannot fit on an empty training set")

        ordered_labels = tuple(labels)
        label_index = {label: index for index, label in enumerate(ordered_labels)}
        vocabulary: dict[str, int] = {}
        # Same vocabulary construction as BagOfWordsNaiveBayes: train only, in
        # first-seen order, no pruning, no minimum document frequency.
        rows: list[dict[int, int]] = []
        targets: list[int] = []
        label_documents = [0] * len(ordered_labels)
        for example in examples:
            index = label_index.get(example.intent)
            if index is None:
                raise ValueError(
                    f"training example has label {example.intent!r}, which is not "
                    f"in the declared label space"
                )
            label_documents[index] += 1
            counts: dict[int, int] = {}
            for token in tokenise(example.text):
                word_index = vocabulary.get(token)
                if word_index is None:
                    word_index = len(vocabulary)
                    vocabulary[token] = word_index
                counts[word_index] = counts.get(word_index, 0) + 1
            rows.append(counts)
            targets.append(index)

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

        example_count = len(rows)
        label_count = len(ordered_labels)
        vocabulary_size = max(len(vocabulary), 1)

        design = np.zeros((example_count, vocabulary_size), dtype=np.float64)
        for row_index, counts in enumerate(rows):
            for word_index, count in counts.items():
                design[row_index, word_index] = float(count)
        target_index = np.asarray(targets, dtype=np.int64)
        one_hot = np.zeros((example_count, label_count), dtype=np.float64)
        one_hot[np.arange(example_count), target_index] = 1.0

        weights = np.zeros((vocabulary_size, label_count), dtype=np.float64)
        intercept = np.zeros(label_count, dtype=np.float64)
        weight_velocity = np.zeros_like(weights)
        intercept_velocity = np.zeros_like(intercept)

        history: list[float] = []
        previous_loss: float | None = None
        converged = False
        for _ in range(self.max_iterations):
            probabilities = _stable_softmax_rows(np, design @ weights + intercept)
            loss = float(
                -np.log(
                    np.maximum(
                        probabilities[np.arange(example_count), target_index],
                        _LOG_FLOOR,
                    )
                ).mean()
                + 0.5 * self.l2 * float((weights * weights).sum())
            )
            history.append(loss)
            if previous_loss is not None:
                improvement = previous_loss - loss
                if improvement <= self.tolerance * max(abs(previous_loss), 1.0):
                    converged = True
                    break
            previous_loss = loss

            residual = (probabilities - one_hot) / example_count
            weight_gradient = design.T @ residual + self.l2 * weights
            intercept_gradient = residual.sum(axis=0)
            weight_velocity = self.momentum * weight_velocity + weight_gradient
            intercept_velocity = self.momentum * intercept_velocity + intercept_gradient
            weights -= self.learning_rate * weight_velocity
            intercept -= self.learning_rate * intercept_velocity

        self._labels = ordered_labels
        self._vocabulary = vocabulary
        self._weights = weights
        self._intercept = intercept
        self._training_examples = example_count
        self._loss_history = tuple(history)
        self._converged = converged
        self._fitted = True
        return self

    # -- prediction ---------------------------------------------------------

    def predict(self, text: str) -> DecisionResult:
        """Softmax distribution over every fitted label for one text.

        A text with characters but no in-vocabulary word tokens returns the
        softmax of the intercept alone, which is this model's analogue of the
        class prior. An empty or whitespace-only text is refused, matching
        ``BagOfWordsNaiveBayes`` and ``tinyai.decision.DecisionModel``.
        """
        self._require_fitted()
        if not text or not text.strip():
            raise ValueError("text must not be empty")
        np = _numpy()
        indices: list[int] = []
        multiplicities: list[float] = []
        seen: dict[int, int] = {}
        for token in tokenise(text):
            word_index = self._vocabulary.get(token)
            if word_index is None:
                continue
            if word_index in seen:
                multiplicities[seen[word_index]] += 1.0
            else:
                seen[word_index] = len(indices)
                indices.append(word_index)
                multiplicities.append(1.0)
        scores = self._intercept
        if indices:
            columns = np.asarray(indices, dtype=np.int64)
            weights = np.asarray(multiplicities, dtype=np.float64)
            scores = scores + self._weights[columns, :].T @ weights
        probabilities = _softmax(self._labels, [float(value) for value in scores])
        choice = min(self._labels, key=lambda label: (-probabilities[label], label))
        return DecisionResult(choice, probabilities)

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise ValueError(
                "predictor has not been fitted; call fit(examples, labels) first"
            )


#: Floor applied to a probability before taking its log, so that a collapsed
#: probability produces a large finite loss rather than an infinity.
_LOG_FLOOR = 1e-300


def _stable_softmax_rows(np: Any, scores: Any) -> Any:
    """Row-wise softmax of a 2-D array, with the usual max subtraction."""
    shifted = scores - scores.max(axis=1, keepdims=True)
    np.exp(shifted, out=shifted)
    shifted /= shifted.sum(axis=1, keepdims=True)
    return shifted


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
