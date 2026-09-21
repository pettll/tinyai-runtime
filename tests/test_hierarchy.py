import inspect
import math
import random

import pytest

from tinyai import hierarchy
from tinyai.hierarchy import (
    byte_derived_bit_probabilities,
    byte_entropy_bits,
    flag_entropy_bits,
    gated_losses,
    losses_from_bit_probabilities,
    mean_steps_per_byte,
    mix_bit_probabilities,
    oracle_mask,
    prefix_masses,
    refine_mask,
    refined_byte_distribution,
    summarise,
    top_probability,
)
from tinyai.ngram import ConditionalCounts

numpy = pytest.importorskip("numpy", reason="numpy lives in the optional experiments extra")

def random_byte_distribution(seed: int) -> list[float]:
    rng = random.Random(seed)
    weights = [rng.random() + 0.01 for _ in range(256)]
    total = sum(weights)
    return [weight / total for weight in weights]

def bit_model(seed: int):
    """Deterministic stand-in for the expensive model: P(next bit = 1 | prefix)."""

    def probability(prefix: tuple[int, ...]) -> float:
        rng = random.Random(f"{seed}:{''.join(str(bit) for bit in prefix)}")
        return 0.05 + 0.9 * rng.random()

    return probability

# -- the refined distribution is a proper distribution ----------------------

@pytest.mark.parametrize("weight", [0.0, 0.1, 0.25, 0.5, 0.75, 1.0])
def test_refined_byte_distribution_sums_to_one(weight):
    distribution = refined_byte_distribution(
        random_byte_distribution(1), bit_model(2), weight
    )
    assert len(distribution) == 256
    assert all(value >= 0.0 for value in distribution)
    assert math.isclose(sum(distribution), 1.0, rel_tol=1e-12)

def test_weight_zero_recovers_the_byte_model_exactly():
    byte_distribution = random_byte_distribution(3)
    refined = refined_byte_distribution(byte_distribution, bit_model(4), 0.0)
    assert refined == pytest.approx(byte_distribution, rel=1e-12)

def test_weight_one_is_replacement_by_the_bit_model():
    probability = bit_model(5)
    refined = refined_byte_distribution(random_byte_distribution(6), probability, 1.0)
    for value in (0, 7, 128, 255):
        expected = 1.0
        prefix: tuple[int, ...] = ()
        for position in range(8):
            bit = (value >> (7 - position)) & 1
            one = probability(prefix)
            expected *= one if bit else 1.0 - one
            prefix = prefix + (bit,)
        assert refined[value] == pytest.approx(expected, rel=1e-12)
    assert math.isclose(sum(refined), 1.0, rel_tol=1e-12)

def test_refined_byte_distribution_is_deterministic():
    arguments = (random_byte_distribution(7), bit_model(8), 0.3)
    assert refined_byte_distribution(*arguments) == refined_byte_distribution(*arguments)

def test_refined_byte_distribution_rejects_bad_input():
    with pytest.raises(ValueError):
        refined_byte_distribution([1.0] * 255, bit_model(9), 0.5)
    with pytest.raises(ValueError):
        refined_byte_distribution(random_byte_distribution(9), bit_model(9), 1.5)
    with pytest.raises(ValueError):
        refined_byte_distribution([0.5] * 256, bit_model(9), 0.5)
    with pytest.raises(ValueError):
        refined_byte_distribution(random_byte_distribution(9), lambda prefix: 2.0, 0.5)

# -- the vectorised path agrees with the reference --------------------------

def test_numpy_path_matches_the_pure_python_reference():
    weight = 0.4
    byte_distribution = random_byte_distribution(11)
    probability = bit_model(12)
    reference = refined_byte_distribution(byte_distribution, probability, weight)

    values = [0, 1, 42, 127, 128, 200, 255]
    dense = numpy.tile(numpy.asarray(byte_distribution), (len(values), 1))
    targets = numpy.asarray(values, dtype=numpy.int64)

    model_bits = numpy.empty((len(values), 8), dtype=numpy.float64)
    for row, value in enumerate(values):
        prefix: tuple[int, ...] = ()
        for position in range(8):
            bit = (value >> (7 - position)) & 1
            one = probability(prefix)
            model_bits[row, position] = one if bit else 1.0 - one
            prefix = prefix + (bit,)

    byte_bits = byte_derived_bit_probabilities(dense, targets)
    refined = mix_bit_probabilities(byte_bits, model_bits, weight)
    losses = losses_from_bit_probabilities(refined)
    expected = numpy.asarray([-math.log2(reference[value]) for value in values])
    assert losses == pytest.approx(expected, rel=1e-10)

def test_byte_derived_bit_probabilities_reproduce_the_byte_model():
    byte_distribution = random_byte_distribution(13)
    values = list(range(0, 256, 17))
    dense = numpy.tile(numpy.asarray(byte_distribution), (len(values), 1))
    byte_bits = byte_derived_bit_probabilities(dense, numpy.asarray(values))
    product = byte_bits.prod(axis=1)
    assert product == pytest.approx([byte_distribution[value] for value in values], rel=1e-12)

def test_prefix_masses_are_consistent_across_levels():
    dense = numpy.tile(numpy.asarray(random_byte_distribution(14)), (3, 1))
    levels = prefix_masses(dense)
    assert [level.shape for level in levels] == [(3, 2 ** i) for i in range(9)]
    for coarse, fine in zip(levels, levels[1:]):
        assert coarse == pytest.approx(fine.reshape(3, coarse.shape[1], 2).sum(axis=2))
    assert levels[0] == pytest.approx(numpy.ones((3, 1)))

def test_vectorised_helpers_are_deterministic():
    dense = numpy.tile(numpy.asarray(random_byte_distribution(15)), (5, 1))
    targets = numpy.asarray([1, 2, 3, 4, 5])
    first = byte_derived_bit_probabilities(dense, targets)
    second = byte_derived_bit_probabilities(dense, targets)
    assert numpy.array_equal(first, second)
    assert numpy.array_equal(byte_entropy_bits(dense), byte_entropy_bits(dense))

# -- gates ------------------------------------------------------------------

def test_gate_thresholds_at_the_extremes_collapse_to_the_two_endpoints():
    dense = numpy.asarray([random_byte_distribution(seed) for seed in range(20, 26)])
    entropy = byte_entropy_bits(dense)
    top = top_probability(dense)

    assert not refine_mask(entropy, math.inf, refine_when="above").any()
    assert refine_mask(entropy, -math.inf, refine_when="above").all()
    assert not refine_mask(top, 0.0, refine_when="below").any()
    assert refine_mask(top, math.inf, refine_when="below").all()

    # A finite threshold beyond the observed range behaves the same way.
    assert not refine_mask(entropy, float(entropy.max()), refine_when="above").any()
    assert not refine_mask(top, float(top.min()), refine_when="below").any()

def test_gate_signals_cannot_read_the_true_byte():
    for function in (byte_entropy_bits, top_probability, refine_mask):
        parameters = set(inspect.signature(function).parameters)
        assert not parameters & {"values", "symbols", "targets", "byte", "true_byte"}

    dense = numpy.asarray([random_byte_distribution(seed) for seed in range(30, 38)])
    entropy = byte_entropy_bits(dense)
    threshold = float(numpy.median(entropy))
    first = refine_mask(entropy, threshold, refine_when="above")
    # The same distributions with different observed bytes must gate identically.
    second = refine_mask(byte_entropy_bits(dense), threshold, refine_when="above")
    assert numpy.array_equal(first, second)

def test_gate_rejects_an_unknown_rule():
    with pytest.raises(ValueError):
        refine_mask(numpy.asarray([0.5]), 0.1, refine_when="sideways")

def test_entropy_and_top_probability_are_the_expected_quantities():
    dense = numpy.zeros((2, 256))
    dense[0, :] = 1.0 / 256.0
    dense[1, 7] = 1.0
    assert byte_entropy_bits(dense) == pytest.approx([8.0, 0.0])
    assert top_probability(dense) == pytest.approx([1.0 / 256.0, 1.0])

# -- oracle and accounting --------------------------------------------------

def test_oracle_is_never_worse_than_either_component():
    rng = numpy.random.default_rng(42)
    byte_losses = rng.random(500) * 8.0
    refined_losses = rng.random(500) * 8.0
    mask = oracle_mask(byte_losses, refined_losses)
    oracle = gated_losses(byte_losses, refined_losses, mask)
    assert (oracle <= byte_losses).all()
    assert (oracle <= refined_losses).all()
    assert oracle.mean() <= byte_losses.mean()
    assert oracle.mean() <= refined_losses.mean()

def test_gated_losses_match_the_two_endpoints():
    byte_losses = numpy.asarray([1.0, 2.0, 3.0])
    refined_losses = numpy.asarray([0.5, 4.0, 3.0])
    none = numpy.zeros(3, dtype=bool)
    every = numpy.ones(3, dtype=bool)
    assert gated_losses(byte_losses, refined_losses, none) == pytest.approx(byte_losses)
    assert gated_losses(byte_losses, refined_losses, every) == pytest.approx(refined_losses)
    assert mean_steps_per_byte(none) == 1.0
    assert mean_steps_per_byte(every) == 9.0

def test_flag_entropy_is_zero_at_the_endpoints_and_one_at_a_half():
    assert flag_entropy_bits(numpy.zeros(10, dtype=bool)) == 0.0
    assert flag_entropy_bits(numpy.ones(10, dtype=bool)) == 0.0
    half = numpy.asarray([True, False] * 5)
    assert flag_entropy_bits(half) == pytest.approx(1.0)

def test_summarise_reports_quality_and_work_together():
    losses = numpy.asarray([2.0, 4.0, 2.0, 4.0])
    mask = numpy.asarray([True, False, True, False])
    summary = summarise("demo", losses, mask)
    assert summary.bits_per_byte == pytest.approx(3.0)
    assert summary.bits_per_bit == pytest.approx(0.375)
    assert summary.refined_fraction == pytest.approx(0.5)
    assert summary.mean_steps_per_byte == pytest.approx(5.0)
    assert summary.as_dict()["name"] == "demo"

# -- benefit gate -----------------------------------------------------------

def test_benefit_gate_refines_only_the_bins_that_pay():
    signal = numpy.asarray([0.0, 1.0, 2.0, 3.0])
    edges = numpy.asarray([1.5])
    byte_losses = numpy.asarray([1.0, 1.0, 5.0, 5.0])
    refined_losses = numpy.asarray([1.0, 1.0, 1.0, 1.0])
    benefits = hierarchy.mean_benefit_per_bin(signal, edges, byte_losses, refined_losses)
    assert benefits == pytest.approx([0.0, 4.0])
    cheap = hierarchy.benefit_gate_mask(signal, edges, benefits, 0.1)
    assert cheap.tolist() == [False, False, True, True]
    expensive = hierarchy.benefit_gate_mask(signal, edges, benefits, 1.0)
    assert not expensive.any()

def test_quantile_bin_edges_are_increasing():
    signal = numpy.linspace(0.0, 1.0, 101)
    edges = hierarchy.quantile_bin_edges(signal, 10)
    assert edges.size == 9
    assert (numpy.diff(edges) > 0).all()

# -- additive numpy helpers on ConditionalCounts ----------------------------

def test_vectorised_distributions_match_the_single_context_path():
    contexts = [0, 1, 1, 2, 2, 2]
    symbols = [1, 0, 2, 2, 2, 1]
    model = ConditionalCounts(alphabet_size=4, alpha=0.5, fallback="unigram", use_numpy=True)
    model.fit(contexts, symbols)
    query = numpy.asarray([0, 1, 2, 9])
    dense = model.distributions(query, alpha=0.5)
    assert dense.sum(axis=1) == pytest.approx(numpy.ones(4))
    for row, context in enumerate(query.tolist()):
        assert dense[row] == pytest.approx(model.distribution(context, alpha=0.5))

def test_vectorised_probabilities_match_the_dense_path():
    contexts = [0, 1, 1, 2, 2, 2]
    symbols = [1, 0, 2, 2, 2, 1]
    model = ConditionalCounts(alphabet_size=4, alpha=0.5, fallback="unigram", use_numpy=True)
    model.fit(contexts, symbols)
    query = numpy.asarray([0, 1, 2, 9])
    observed = numpy.asarray([1, 2, 3, 0])
    scored = model.probabilities(query, observed, alpha=0.5)
    dense = model.distributions(query, alpha=0.5)
    assert scored == pytest.approx(dense[numpy.arange(4), observed])

def test_from_sparse_counts_equals_fitting_the_sequence():
    contexts = [0, 1, 1, 2, 2, 2]
    symbols = [1, 0, 2, 2, 2, 1]
    fitted = ConditionalCounts(alphabet_size=4, alpha=0.5, fallback="unigram", use_numpy=True)
    fitted.fit(contexts, symbols)
    keys = numpy.asarray(contexts) * 4 + numpy.asarray(symbols)
    unique, counts = numpy.unique(keys, return_counts=True)
    rebuilt = ConditionalCounts.from_sparse_counts(
        alphabet_size=4, keys=unique, counts=counts, alpha=0.5, fallback="unigram"
    )
    assert rebuilt.training_symbols == fitted.training_symbols
    assert rebuilt.stored_contexts == fitted.stored_contexts
    assert rebuilt.stored_entries == fitted.stored_entries
    query = numpy.asarray([0, 1, 2, 9])
    assert rebuilt.distributions(query) == pytest.approx(fitted.distributions(query))
    assert rebuilt.evaluate(contexts, symbols) == fitted.evaluate(contexts, symbols)

def test_from_sparse_counts_rejects_unsorted_or_empty_input():
    with pytest.raises(ValueError):
        ConditionalCounts.from_sparse_counts(
            alphabet_size=4, keys=numpy.asarray([3, 1]), counts=numpy.asarray([1, 1])
        )
    with pytest.raises(ValueError):
        ConditionalCounts.from_sparse_counts(
            alphabet_size=4, keys=numpy.asarray([], dtype=numpy.int64), counts=numpy.asarray([])
        )
    with pytest.raises(ValueError):
        ConditionalCounts.from_sparse_counts(
            alphabet_size=4, keys=numpy.asarray([0, 1]), counts=numpy.asarray([1, 0])
        )
