"""N-gram (order-N Markov) reference predictors over integer symbol sequences.

These are deliberately simple count-based baselines: additive (Lidstone)
smoothing, sparse counts, no interpolation and no context mixing. They exist to
measure how much structure a representation exposes, not to be a strong model.

The alphabet is any set of integers ``0 .. alphabet_size - 1``, so the same code
serves bits (alphabet 2), bytes (alphabet 256) or any other symbol set.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import sys
from typing import Any, Sequence

FALLBACKS = ("uniform", "unigram")

@dataclass(frozen=True)
class EvaluationResult:
    """Held-out evaluation of a count model."""

    evaluated_symbols: int
    cross_entropy_bits_per_symbol: float
    top1_accuracy: float
    unseen_context_fraction: float

class ConditionalCounts:
    """Sparse conditional count table over integer context ids and symbols.

    Reference baseline. The probability of symbol ``s`` in a context seen during
    training is the additive-smoothed estimate

        P(s | c) = (count(c, s) + alpha) / (total(c) + alpha * alphabet_size)

    ``alpha = 1`` is Laplace and ``alpha = 0.5`` is the Krichevsky-Trofimov
    estimator; any positive alpha is allowed and the benchmark selects it on a
    validation split. Contexts never seen during training are handled
    explicitly by ``fallback``: ``"uniform"`` (which is exactly what the formula
    above degenerates to when ``total(c) = 0``) or ``"unigram"`` (the smoothed
    order-0 distribution, a one-step backoff). The fraction of evaluated symbols
    that fall in unseen contexts is always reported.

    Ties in the top-1 prediction are broken towards the smallest symbol id, so
    results are deterministic.
    """

    def __init__(
        self,
        *,
        alphabet_size: int,
        alpha: float = 1.0,
        fallback: str = "uniform",
        use_numpy: bool = False,
    ) -> None:
        if alphabet_size < 2:
            raise ValueError("alphabet_size must be >= 2")
        if alpha <= 0.0:
            raise ValueError("alpha must be > 0")
        if fallback not in FALLBACKS:
            raise ValueError(f"fallback must be one of {FALLBACKS}")
        self.alphabet_size = alphabet_size
        self.alpha = alpha
        self.fallback = fallback
        self.use_numpy = use_numpy
        if use_numpy and _numpy() is None:
            raise ValueError("use_numpy requires numpy, which is not importable")
        self._fitted = False
        self._training_symbols = 0
        # Pure-Python state.
        self._counts: dict[int, dict[int, int]] = {}
        self._totals: dict[int, int] = {}
        self._best: dict[int, int] = {}
        self._unigram: list[int] = [0] * alphabet_size
        # numpy state (sorted arrays, looked up with searchsorted).
        self._keys: Any = None
        self._key_counts: Any = None
        self._context_ids: Any = None
        self._context_totals: Any = None
        self._context_best: Any = None
        self._unigram_array: Any = None
        self._context_entropies: Any = None

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def training_symbols(self) -> int:
        return self._training_symbols

    @property
    def stored_contexts(self) -> int:
        """Number of distinct contexts with at least one observation."""
        if not self._fitted:
            return 0
        return len(self._totals) if not self.use_numpy else int(self._context_ids.size)

    @property
    def stored_entries(self) -> int:
        """Number of stored (context, symbol) counts, i.e. stored parameters."""
        if not self._fitted:
            return 0
        if not self.use_numpy:
            return sum(len(row) for row in self._counts.values())
        return int(self._keys.size)

    def size_bytes(self) -> int:
        """Bytes of state actually stored.

        For the numpy backend this is the exact buffer size. For the
        pure-Python backend it is a ``sys.getsizeof`` measurement of the stored
        containers, which counts dictionary overhead but not the shared small
        integer objects.
        """
        if not self._fitted:
            return 0
        if self.use_numpy:
            arrays = (
                self._keys,
                self._key_counts,
                self._context_ids,
                self._context_totals,
                self._context_best,
                self._unigram_array,
            )
            return int(sum(array.nbytes for array in arrays))
        total = sys.getsizeof(self._counts) + sys.getsizeof(self._totals)
        total += sys.getsizeof(self._best) + sys.getsizeof(self._unigram)
        total += sum(sys.getsizeof(row) for row in self._counts.values())
        return total

    def fit(self, context_ids: Sequence[int], symbols: Sequence[int]) -> "ConditionalCounts":
        if len(context_ids) != len(symbols):
            raise ValueError("context_ids and symbols must have the same length")
        if len(symbols) == 0:
            raise ValueError("cannot fit on an empty sequence")
        if self.use_numpy:
            self._fit_numpy(context_ids, symbols)
        else:
            self._fit_python(context_ids, symbols)
        self._fitted = True
        self._training_symbols = len(symbols)
        return self

    def distribution(self, context_id: int, *, alpha: float | None = None) -> list[float]:
        """Full probability vector for one context. Always a pure-Python path."""
        self._require_fitted()
        alpha = self._resolve_alpha(alpha)
        counts, total = self._lookup(context_id)
        if total == 0:
            return self._fallback_distribution(alpha)
        denominator = total + alpha * self.alphabet_size
        return [(counts.get(symbol, 0) + alpha) / denominator for symbol in range(self.alphabet_size)]

    def evaluate(
        self,
        context_ids: Sequence[int],
        symbols: Sequence[int],
        *,
        alpha: float | None = None,
    ) -> EvaluationResult:
        self._require_fitted()
        if len(context_ids) != len(symbols):
            raise ValueError("context_ids and symbols must have the same length")
        if len(symbols) == 0:
            raise ValueError("cannot evaluate an empty sequence")
        alpha = self._resolve_alpha(alpha)
        if self.use_numpy:
            return self._evaluate_numpy(context_ids, symbols, alpha)
        return self._evaluate_python(context_ids, symbols, alpha)

    def probabilities(
        self, context_ids: Any, symbols: Any, *, alpha: float | None = None
    ) -> Any:
        """Per-symbol conditional probabilities, vectorised. Requires numpy.

        Same estimator as :meth:`evaluate`, but it returns the probability of
        every observed symbol instead of aggregating them.
        """
        np = self._require_numpy()
        self._require_fitted()
        alpha = self._resolve_alpha(alpha)
        contexts = np.asarray(context_ids, dtype=np.int64)
        values = np.asarray(symbols, dtype=np.int64)
        if contexts.shape != values.shape:
            raise ValueError("context_ids and symbols must have the same shape")
        if values.size == 0:
            raise ValueError("cannot score an empty sequence")
        if int(values.min()) < 0 or int(values.max()) >= self.alphabet_size:
            raise ValueError("symbols must be in [0, alphabet_size)")
        counts, totals, seen = self._lookup_numpy(contexts, values)
        fallback = np.asarray(self._fallback_distribution(alpha), dtype=np.float64)
        conditional = (counts + alpha) / (totals + alpha * self.alphabet_size)
        return np.where(seen, conditional, fallback[values])

    def distributions(self, context_ids: Any, *, alpha: float | None = None) -> Any:
        """Dense ``(len(context_ids), alphabet_size)`` probability matrix.

        Vectorised equivalent of calling :meth:`distribution` on each context.
        Requires numpy. The caller controls peak memory by chunking the input.
        """
        np = self._require_numpy()
        self._require_fitted()
        alpha = self._resolve_alpha(alpha)
        contexts = np.asarray(context_ids, dtype=np.int64)
        if contexts.ndim != 1:
            raise ValueError("context_ids must be one-dimensional")
        if contexts.size == 0:
            raise ValueError("cannot score an empty sequence")
        rows = contexts.size
        counts = np.zeros((rows, self.alphabet_size), dtype=np.float64)
        bases = contexts * self.alphabet_size
        starts = np.searchsorted(self._keys, bases)
        stops = np.searchsorted(self._keys, bases + self.alphabet_size)
        lengths = stops - starts
        total_entries = int(lengths.sum())
        if total_entries:
            row_of_entry = np.repeat(np.arange(rows), lengths)
            offsets = np.arange(total_entries) - np.repeat(
                np.cumsum(lengths) - lengths, lengths
            )
            entries = starts[row_of_entry] + offsets
            symbols = self._keys[entries] - bases[row_of_entry]
            counts[row_of_entry, symbols] = self._key_counts[entries]
        totals = counts.sum(axis=1)
        seen = totals > 0
        fallback = np.asarray(self._fallback_distribution(alpha), dtype=np.float64)
        dense = (counts + alpha) / (totals + alpha * self.alphabet_size)[:, None]
        dense[~seen] = fallback
        return dense

    def context_signals(self, context_ids: Any) -> dict[str, Any]:
        """Cheap per-context gate signals, vectorised. Requires numpy.

        None of these needs the dense 256-value distribution, which in step 2
        cost about as much CPU as the prediction itself. All four are read from
        the sparse count table:

        ``seen``            was this context observed in training at all
        ``total``           number of training observations of this context
        ``distinct``        number of distinct successors observed
        ``sparse_entropy``  entropy in bits of the unsmoothed empirical
                            distribution over the observed successors only,
                            ignoring the smoothing mass spread over the unseen
                            part of the alphabet

        ``sparse_entropy`` is precomputed once per stored context on first use
        (an extra 8 bytes per context of model state, reported separately), so
        at prediction time all four are array lookups.
        """
        np = self._require_numpy()
        self._require_fitted()
        contexts = np.asarray(context_ids, dtype=np.int64)
        if contexts.ndim != 1:
            raise ValueError("context_ids must be one-dimensional")
        position = np.minimum(
            np.searchsorted(self._context_ids, contexts), self._context_ids.size - 1
        )
        seen = self._context_ids[position] == contexts
        total = np.where(seen, self._context_totals[position], 0).astype(np.int64)
        bases = contexts * self.alphabet_size
        starts = np.searchsorted(self._keys, bases)
        stops = np.searchsorted(self._keys, bases + self.alphabet_size)
        distinct = (stops - starts).astype(np.int64)
        entropies = self._sparse_entropies()
        sparse_entropy = np.where(seen, entropies[position], 0.0)
        return {
            "seen": seen,
            "total": total,
            "distinct": distinct,
            "sparse_entropy": sparse_entropy,
        }

    def sparse_entropy_table_bytes(self) -> int:
        """Bytes of the cached per-context sparse-entropy table, 0 if unused."""
        if self._context_entropies is None:
            return 0
        return int(self._context_entropies.nbytes)

    def _sparse_entropies(self) -> Any:
        if self._context_entropies is not None:
            return self._context_entropies
        np = _numpy()
        key_contexts = self._keys // self.alphabet_size
        starts = np.flatnonzero(
            np.concatenate(([True], key_contexts[1:] != key_contexts[:-1]))
        )
        totals = np.add.reduceat(self._key_counts, starts).astype(np.float64)
        group_sizes = np.diff(np.append(starts, self._keys.size))
        group_of_key = np.repeat(np.arange(starts.size), group_sizes)
        share = self._key_counts / totals[group_of_key]
        terms = -share * np.log2(share)
        self._context_entropies = np.add.reduceat(terms, starts)
        return self._context_entropies

    def _lookup_numpy(self, contexts: Any, values: Any) -> tuple[Any, Any, Any]:
        np = _numpy()
        keys = contexts * self.alphabet_size + values
        key_position = np.minimum(np.searchsorted(self._keys, keys), self._keys.size - 1)
        key_hit = self._keys[key_position] == keys
        counts = np.where(key_hit, self._key_counts[key_position], 0)
        context_position = np.minimum(
            np.searchsorted(self._context_ids, contexts), self._context_ids.size - 1
        )
        seen = self._context_ids[context_position] == contexts
        totals = np.where(seen, self._context_totals[context_position], 0)
        return counts, totals, seen

    def _require_numpy(self) -> Any:
        np = _numpy()
        if np is None:
            raise ValueError("this method requires numpy, which is not importable")
        if not self.use_numpy:
            raise ValueError("this method requires the numpy backend (use_numpy=True)")
        return np

    # -- pure-Python backend ------------------------------------------------

    def _fit_python(self, context_ids: Sequence[int], symbols: Sequence[int]) -> None:
        counts: dict[int, dict[int, int]] = {}
        totals: dict[int, int] = {}
        unigram = [0] * self.alphabet_size
        for context_id, symbol in zip(context_ids, symbols):
            self._check_symbol(symbol)
            row = counts.setdefault(context_id, {})
            row[symbol] = row.get(symbol, 0) + 1
            totals[context_id] = totals.get(context_id, 0) + 1
            unigram[symbol] += 1
        self._counts = counts
        self._totals = totals
        self._unigram = unigram
        self._best = {
            context_id: min(row, key=lambda symbol: (-row[symbol], symbol))
            for context_id, row in counts.items()
        }

    def _evaluate_python(
        self, context_ids: Sequence[int], symbols: Sequence[int], alpha: float
    ) -> EvaluationResult:
        fallback = self._fallback_distribution(alpha)
        fallback_best = min(range(self.alphabet_size), key=lambda s: (-fallback[s], s))
        nll = 0.0
        correct = 0
        unseen = 0
        for context_id, symbol in zip(context_ids, symbols):
            self._check_symbol(symbol)
            counts, total = self._lookup(context_id)
            if total == 0:
                unseen += 1
                probability = fallback[symbol]
                prediction = fallback_best
            else:
                probability = (counts.get(symbol, 0) + alpha) / (total + alpha * self.alphabet_size)
                prediction = self._best[context_id]
            nll -= math.log2(probability)
            correct += prediction == symbol
        evaluated = len(symbols)
        return EvaluationResult(
            evaluated_symbols=evaluated,
            cross_entropy_bits_per_symbol=nll / evaluated,
            top1_accuracy=correct / evaluated,
            unseen_context_fraction=unseen / evaluated,
        )

    # -- numpy backend ------------------------------------------------------

    @classmethod
    def from_sparse_counts(
        cls,
        *,
        alphabet_size: int,
        keys: Any,
        counts: Any,
        alpha: float = 1.0,
        fallback: str = "uniform",
        training_symbols: int | None = None,
    ) -> "ConditionalCounts":
        """Build a fitted numpy-backed model from precomputed counts.

        ``keys`` holds ``context_id * alphabet_size + symbol`` values, strictly
        increasing, and ``counts`` the matching observation counts. This exists
        so a driver can accumulate counts in fixed-size chunks (for example with
        ``numpy.bincount``) instead of materialising one context id per symbol,
        which dominates peak RSS on long sequences. The result is identical to
        :meth:`fit` on a sequence with the same counts.
        """
        np = _numpy()
        if np is None:
            raise ValueError("from_sparse_counts requires numpy, which is not importable")
        model = cls(
            alphabet_size=alphabet_size, alpha=alpha, fallback=fallback, use_numpy=True
        )
        unique_keys = np.asarray(keys, dtype=np.int64)
        key_counts = np.asarray(counts, dtype=np.int64)
        if unique_keys.shape != key_counts.shape or unique_keys.ndim != 1:
            raise ValueError("keys and counts must be 1-D arrays of the same length")
        if unique_keys.size == 0:
            raise ValueError("cannot build a model from an empty count table")
        if int(key_counts.min()) <= 0:
            raise ValueError("counts must all be > 0")
        if unique_keys.size > 1 and not bool((np.diff(unique_keys) > 0).all()):
            raise ValueError("keys must be strictly increasing")
        if int(unique_keys.min()) < 0:
            raise ValueError("keys must be non-negative")
        model._set_numpy_state(unique_keys, key_counts)
        model._fitted = True
        total = int(key_counts.sum())
        if training_symbols is not None and training_symbols != total:
            raise ValueError("training_symbols does not match the sum of counts")
        model._training_symbols = total
        return model

    def _fit_numpy(self, context_ids: Sequence[int], symbols: Sequence[int]) -> None:
        np = _numpy()
        contexts = np.asarray(context_ids, dtype=np.int64)
        values = np.asarray(symbols, dtype=np.int64)
        if values.size and (int(values.min()) < 0 or int(values.max()) >= self.alphabet_size):
            raise ValueError("symbols must be in [0, alphabet_size)")
        keys = contexts * self.alphabet_size + values
        unique_keys, counts = np.unique(keys, return_counts=True)
        self._set_numpy_state(unique_keys, counts.astype(np.int64))

    def _set_numpy_state(self, unique_keys: Any, counts: Any) -> None:
        np = _numpy()
        key_contexts = unique_keys // self.alphabet_size
        key_symbols = unique_keys - key_contexts * self.alphabet_size
        starts = np.flatnonzero(
            np.concatenate(([True], key_contexts[1:] != key_contexts[:-1]))
        )
        group_sizes = np.diff(np.append(starts, unique_keys.size))
        group_of_key = np.repeat(np.arange(starts.size), group_sizes)
        group_max = np.maximum.reduceat(counts, starts)
        is_max = counts == group_max[group_of_key]
        max_positions = np.flatnonzero(is_max)
        _, first = np.unique(group_of_key[max_positions], return_index=True)
        best = np.empty(starts.size, dtype=np.int64)
        best[group_of_key[max_positions[first]]] = key_symbols[max_positions[first]]
        self._keys = unique_keys
        self._key_counts = counts.astype(np.int64)
        self._context_ids = key_contexts[starts]
        self._context_totals = np.add.reduceat(counts, starts).astype(np.int64)
        self._context_best = best
        self._unigram_array = np.bincount(
            key_symbols, weights=counts, minlength=self.alphabet_size
        ).astype(np.int64)
        self._unigram = [int(value) for value in self._unigram_array]
        self._context_entropies = None

    def _evaluate_numpy(
        self, context_ids: Sequence[int], symbols: Sequence[int], alpha: float
    ) -> EvaluationResult:
        np = _numpy()
        contexts = np.asarray(context_ids, dtype=np.int64)
        values = np.asarray(symbols, dtype=np.int64)
        if int(values.min()) < 0 or int(values.max()) >= self.alphabet_size:
            raise ValueError("symbols must be in [0, alphabet_size)")
        keys = contexts * self.alphabet_size + values
        key_position = np.minimum(np.searchsorted(self._keys, keys), self._keys.size - 1)
        key_hit = self._keys[key_position] == keys
        counts = np.where(key_hit, self._key_counts[key_position], 0)
        context_position = np.minimum(
            np.searchsorted(self._context_ids, contexts), self._context_ids.size - 1
        )
        seen = self._context_ids[context_position] == contexts
        totals = np.where(seen, self._context_totals[context_position], 0)

        fallback = np.asarray(self._fallback_distribution(alpha), dtype=np.float64)
        fallback_best = int(np.lexsort((np.arange(self.alphabet_size), -fallback))[0])
        conditional = (counts + alpha) / (totals + alpha * self.alphabet_size)
        probabilities = np.where(seen, conditional, fallback[values])
        predictions = np.where(seen, self._context_best[context_position], fallback_best)
        evaluated = int(values.size)
        return EvaluationResult(
            evaluated_symbols=evaluated,
            cross_entropy_bits_per_symbol=float(-np.log2(probabilities).sum() / evaluated),
            top1_accuracy=float((predictions == values).sum() / evaluated),
            unseen_context_fraction=float((~seen).sum() / evaluated),
        )

    # -- shared helpers -----------------------------------------------------

    def _lookup(self, context_id: int) -> tuple[dict[int, int], int]:
        if not self.use_numpy:
            return self._counts.get(context_id, {}), self._totals.get(context_id, 0)
        np = _numpy()
        position = int(np.searchsorted(self._context_ids, context_id))
        if position >= self._context_ids.size or int(self._context_ids[position]) != context_id:
            return {}, 0
        start = int(np.searchsorted(self._keys, context_id * self.alphabet_size))
        stop = int(np.searchsorted(self._keys, (context_id + 1) * self.alphabet_size))
        row = {
            int(self._keys[index]) - context_id * self.alphabet_size: int(self._key_counts[index])
            for index in range(start, stop)
        }
        return row, int(self._context_totals[position])

    def _fallback_distribution(self, alpha: float) -> list[float]:
        if self.fallback == "uniform":
            return [1.0 / self.alphabet_size] * self.alphabet_size
        total = sum(self._unigram)
        denominator = total + alpha * self.alphabet_size
        return [(count + alpha) / denominator for count in self._unigram]

    def _resolve_alpha(self, alpha: float | None) -> float:
        if alpha is None:
            return self.alpha
        if alpha <= 0.0:
            raise ValueError("alpha must be > 0")
        return alpha

    def _check_symbol(self, symbol: int) -> None:
        if not 0 <= symbol < self.alphabet_size:
            raise ValueError("symbols must be in [0, alphabet_size)")

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise ValueError("model has not been fitted")

class NGramModel:
    """Order-N Markov predictor over a symbol sequence.

    Reference baseline, not a tuned model. ``order`` is measured in symbols, so
    an order-8 bit model and an order-1 byte model both look one byte back, but
    the bit model needs eight sequential prediction steps per byte.

    The first ``order`` symbols of a sequence have no full context and are not
    evaluated; both training and evaluation treat the sequence they are given as
    standalone, so a held-out slice never borrows context from the training
    slice.
    """

    def __init__(
        self,
        *,
        alphabet_size: int,
        order: int,
        alpha: float = 1.0,
        fallback: str = "uniform",
        use_numpy: bool = False,
    ) -> None:
        if order < 0:
            raise ValueError("order must be >= 0")
        self.order = order
        self.counts = ConditionalCounts(
            alphabet_size=alphabet_size,
            alpha=alpha,
            fallback=fallback,
            use_numpy=use_numpy,
        )

    @property
    def alphabet_size(self) -> int:
        return self.counts.alphabet_size

    @property
    def alpha(self) -> float:
        return self.counts.alpha

    @property
    def stored_contexts(self) -> int:
        return self.counts.stored_contexts

    @property
    def stored_entries(self) -> int:
        return self.counts.stored_entries

    def size_bytes(self) -> int:
        return self.counts.size_bytes()

    def fit(self, sequence: Sequence[int]) -> "NGramModel":
        contexts, symbols = self._split(sequence)
        self.counts.fit(contexts, symbols)
        return self

    def distribution(self, context: Sequence[int], *, alpha: float | None = None) -> list[float]:
        if len(context) != self.order:
            raise ValueError(f"context must have exactly {self.order} symbols")
        return self.counts.distribution(self.context_id(context), alpha=alpha)

    def evaluate(self, sequence: Sequence[int], *, alpha: float | None = None) -> EvaluationResult:
        contexts, symbols = self._split(sequence)
        return self.counts.evaluate(contexts, symbols, alpha=alpha)

    def context_id(self, context: Sequence[int]) -> int:
        identifier = 0
        for symbol in context:
            if not 0 <= symbol < self.alphabet_size:
                raise ValueError("context symbols must be in [0, alphabet_size)")
            identifier = identifier * self.alphabet_size + symbol
        return identifier

    def _split(self, sequence: Sequence[int]) -> tuple[list[int], list[int]]:
        if len(sequence) <= self.order:
            raise ValueError("sequence is shorter than the context order")
        contexts = context_ids(sequence, self.order, self.alphabet_size)
        return contexts, list(sequence[self.order:])

def context_ids(sequence: Sequence[int], order: int, alphabet_size: int) -> list[int]:
    """Packed context ids for every position with a full context (pure Python)."""
    if order < 0:
        raise ValueError("order must be >= 0")
    if len(sequence) <= order:
        raise ValueError("sequence is shorter than the context order")
    if order == 0:
        return [0] * (len(sequence) - order)
    identifiers: list[int] = []
    for index in range(order, len(sequence)):
        identifier = 0
        for symbol in sequence[index - order:index]:
            identifier = identifier * alphabet_size + symbol
        identifiers.append(identifier)
    return identifiers

def context_ids_numpy(sequence: Any, order: int, alphabet_size: int) -> Any:
    """Vectorised equivalent of :func:`context_ids`. Requires numpy."""
    np = _numpy()
    if np is None:
        raise ValueError("context_ids_numpy requires numpy, which is not importable")
    if order < 0:
        raise ValueError("order must be >= 0")
    values = np.asarray(sequence, dtype=np.int64)
    if values.size <= order:
        raise ValueError("sequence is shorter than the context order")
    length = values.size - order
    identifiers = np.zeros(length, dtype=np.int64)
    for offset in range(order):
        identifiers = identifiers * alphabet_size + values[offset:offset + length]
    return identifiers

def _numpy() -> Any:
    try:
        import numpy
    except ImportError:
        return None
    return numpy
