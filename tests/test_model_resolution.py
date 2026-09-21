import inspect
import math
import random

import pytest

from tinyai import hierarchy
from tinyai.ngram import ConditionalCounts

numpy = pytest.importorskip("numpy", reason="numpy lives in the optional experiments extra")

def random_distribution(rng: random.Random, size: int) -> list[float]:
    raw = [rng.random() + 0.01 for _ in range(size)]
    total = sum(raw)
    return [value / total for value in raw]

def random_simplex(rng: random.Random, size: int) -> list[float]:
    return random_distribution(rng, size)

def random_matrix(seed: int, rows: int, components: int):
    rng = numpy.random.default_rng(seed)
    return rng.uniform(0.001, 1.0, size=(rows, components))

# -- normalisation and agreement with the reference -------------------------

def test_mixed_distribution_is_normalised():
    rng = random.Random(7)
    for size, count in [(2, 2), (5, 3), (16, 4), (256, 6)]:
        components = [random_distribution(rng, size) for _ in range(count)]
        weights = random_simplex(rng, count)
        mixed = hierarchy.mixed_distribution(components, weights)
        assert len(mixed) == size
        assert all(value >= 0.0 for value in mixed)
        assert sum(mixed) == pytest.approx(1.0, abs=1e-12)

def test_mixture_probabilities_match_the_reference():
    rng = random.Random(11)
    components = [random_distribution(rng, 6) for _ in range(3)]
    weights = [0.5, 0.3, 0.2]
    mixed = hierarchy.mixed_distribution(components, weights)
    for target in range(6):
        stacked = numpy.asarray([[component[target] for component in components]])
        pooled = hierarchy.mixture_probabilities(stacked, weights)
        assert abs(float(pooled[0]) - mixed[target]) < 1e-12
        losses = hierarchy.mixture_losses(stacked, weights)
        assert abs(float(losses[0]) + math.log2(mixed[target])) < 1e-12

# -- determinism ------------------------------------------------------------

def test_fit_mixture_weights_is_deterministic():
    matrix = random_matrix(1, 200, 4)
    first = hierarchy.fit_mixture_weights(matrix)
    second = hierarchy.fit_mixture_weights(matrix)
    assert numpy.array_equal(first, second)

def test_fit_binned_mixture_weights_is_deterministic():
    matrix = random_matrix(2, 300, 3)
    bins = numpy.arange(300) % 3
    first = hierarchy.fit_binned_mixture_weights(matrix, bins, 3, min_count=10)
    second = hierarchy.fit_binned_mixture_weights(matrix, bins, 3, min_count=10)
    assert numpy.array_equal(first, second)

# -- EM behaviour -----------------------------------------------------------

def test_fit_mixture_weights_favours_the_better_component():
    matrix = numpy.full((100, 2), 0.01)
    matrix[:, 0] = 0.9
    weights = hierarchy.fit_mixture_weights(matrix)
    assert weights[0] > 0.9
    assert float(weights.min()) >= 0.0
    assert float(weights.sum()) == pytest.approx(1.0, abs=1e-12)

def test_fit_mixture_weights_does_not_lose_to_uniform_weights():
    for seed in range(5):
        matrix = random_matrix(seed, 150, 4)
        fitted = hierarchy.fit_mixture_weights(matrix)
        uniform = numpy.full(4, 0.25)
        fitted_loss = float(hierarchy.mixture_losses(matrix, fitted).mean())
        uniform_loss = float(hierarchy.mixture_losses(matrix, uniform).mean())
        assert fitted_loss <= uniform_loss + 1e-12

# -- degenerate and boundary cases ------------------------------------------

def test_single_component_mixture_returns_that_components_loss():
    matrix = random_matrix(3, 20, 1)
    losses = hierarchy.mixture_losses(matrix, [1.0])
    assert numpy.array_equal(losses, -numpy.log2(matrix[:, 0]))
    assert hierarchy.fit_mixture_weights(matrix).tolist() == [1.0]

def test_one_bin_equals_the_global_fit():
    matrix = random_matrix(4, 120, 3)
    bins = numpy.zeros(120, dtype=int)
    table = hierarchy.fit_binned_mixture_weights(matrix, bins, 1, min_count=1)
    assert table.shape == (1, 3)
    assert numpy.array_equal(table[0], hierarchy.fit_mixture_weights(matrix))

def test_sparse_bin_falls_back_to_the_global_weights():
    matrix = random_matrix(5, 110, 3)
    bins = numpy.zeros(110, dtype=int)
    bins[:10] = 1
    table = hierarchy.fit_binned_mixture_weights(matrix, bins, 3, min_count=50)
    global_weights = hierarchy.fit_mixture_weights(matrix)
    assert numpy.array_equal(table[1], global_weights)
    assert numpy.array_equal(table[2], global_weights)
    assert numpy.array_equal(table[0], hierarchy.fit_mixture_weights(matrix[10:]))

def test_binned_losses_use_each_rows_own_weights():
    matrix = numpy.asarray([[0.5, 0.25], [0.5, 0.25]])
    table = numpy.asarray([[1.0, 0.0], [0.0, 1.0]])
    losses = hierarchy.binned_mixture_losses(matrix, numpy.asarray([0, 1]), table)
    assert losses.tolist() == [1.0, 2.0]

# -- validation -------------------------------------------------------------

def test_check_weights_rejects_bad_weights():
    for weights, count in [([1.5, -0.5], 2), ([0.5, 0.4], 2), ([1.0], 2), ([0.5, 0.25, 0.25], 2)]:
        with pytest.raises(ValueError):
            hierarchy.check_weights(weights, count)
    assert hierarchy.check_weights([0.25, 0.75], 2).tolist() == [0.25, 0.75]

def test_mixture_probabilities_rejects_bad_weights():
    matrix = numpy.full((3, 2), 0.5)
    for weights in ([1.5, -0.5], [0.5, 0.4], [1.0], [0.4, 0.3, 0.3]):
        with pytest.raises(ValueError):
            hierarchy.mixture_probabilities(matrix, weights)

def test_mixed_distribution_rejects_bad_input():
    good = [0.5, 0.5]
    with pytest.raises(ValueError):
        hierarchy.mixed_distribution([good, good], [1.5, -0.5])
    with pytest.raises(ValueError):
        hierarchy.mixed_distribution([good, good], [0.5, 0.4])
    with pytest.raises(ValueError):
        hierarchy.mixed_distribution([good, good], [1.0])
    with pytest.raises(ValueError):
        hierarchy.mixed_distribution([good, [0.2, 0.3, 0.5]], [0.5, 0.5])
    with pytest.raises(ValueError):
        hierarchy.mixed_distribution([], [])

def test_fit_binned_mixture_weights_rejects_out_of_range_bins():
    matrix = random_matrix(6, 4, 2)
    with pytest.raises(ValueError):
        hierarchy.fit_binned_mixture_weights(matrix, numpy.asarray([0, 1, 2, 0]), 2, min_count=1)
    with pytest.raises(ValueError):
        hierarchy.fit_binned_mixture_weights(matrix, numpy.asarray([0, -1, 1, 0]), 2, min_count=1)

# -- lookup cost ------------------------------------------------------------

def test_mean_lookups_per_byte():
    assert hierarchy.mean_lookups_per_byte(numpy.zeros(4, dtype=bool)) == 1.0
    assert hierarchy.mean_lookups_per_byte(numpy.ones(4, dtype=bool)) == 2.0
    assert hierarchy.mean_lookups_per_byte(numpy.asarray([True, False, True, False])) == 1.5

def test_mean_lookups_per_byte_rejects_an_empty_mask():
    with pytest.raises(ValueError):
        hierarchy.mean_lookups_per_byte(numpy.asarray([], dtype=bool))

# -- ConditionalCounts.context_signals --------------------------------------

def signal_model() -> ConditionalCounts:
    # Context 0 → successors 1, 2. Context 1 → successor 0 three times.
    # Context 3 → successor 3 three times, successor 1 once.
    contexts = [0, 0, 1, 1, 1, 3, 3, 3, 3]
    symbols = [1, 2, 0, 0, 0, 3, 3, 3, 1]
    model = ConditionalCounts(alphabet_size=4, alpha=0.5, fallback="unigram", use_numpy=True)
    model.fit(contexts, symbols)
    return model

def test_context_signals_counts_and_flags():
    signals = signal_model().context_signals(numpy.asarray([0, 1, 3]))
    assert signals["seen"].tolist() == [True, True, True]
    assert signals["total"].tolist() == [2, 3, 4]
    assert signals["distinct"].tolist() == [2, 1, 2]

def test_context_signals_sparse_entropy():
    entropy = signal_model().context_signals(numpy.asarray([0, 1, 3]))["sparse_entropy"]
    skewed = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
    assert entropy[0] == pytest.approx(1.0, abs=1e-12)
    assert entropy[1] == 0.0
    assert entropy[2] == pytest.approx(skewed, abs=1e-12)

def test_context_signals_unseen_context():
    # 2 lies between stored contexts, 9 lies beyond the last one.
    signals = signal_model().context_signals(numpy.asarray([2, 9]))
    assert signals["seen"].tolist() == [False, False]
    assert signals["total"].tolist() == [0, 0]
    assert signals["distinct"].tolist() == [0, 0]
    assert signals["sparse_entropy"].tolist() == [0.0, 0.0]

def test_context_signals_rejects_two_dimensional_input():
    with pytest.raises(ValueError):
        signal_model().context_signals(numpy.asarray([[0, 1], [1, 3]]))

def test_sparse_entropy_table_is_reported_after_first_use():
    model = signal_model()
    assert model.sparse_entropy_table_bytes() == 0
    model.context_signals(numpy.asarray([0]))
    assert model.sparse_entropy_table_bytes() == 3 * 8

def test_context_signals_only_reads_context_ids():
    parameters = list(inspect.signature(ConditionalCounts.context_signals).parameters)
    assert parameters == ["self", "context_ids"]
