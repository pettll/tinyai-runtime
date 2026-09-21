import math
import random

import pytest

from tinyai.ngram import ConditionalCounts, NGramModel, context_ids, context_ids_numpy

numpy = pytest.importorskip("numpy", reason="numpy lives in the optional experiments extra")

BINARY = [0, 1, 1, 0, 1, 1, 0, 1]

def test_distribution_is_normalised_for_seen_and_unseen_contexts():
    model = NGramModel(alphabet_size=4, order=1, alpha=0.5).fit([0, 1, 0, 1, 2])
    for fallback_model in (model, NGramModel(alphabet_size=4, order=1, alpha=0.5, fallback="unigram").fit([0, 1, 0, 1, 2])):
        seen = fallback_model.distribution([0])
        unseen = fallback_model.distribution([3])
        assert math.isclose(sum(seen), 1.0, rel_tol=1e-12)
        assert math.isclose(sum(unseen), 1.0, rel_tol=1e-12)
        assert all(probability > 0.0 for probability in seen + unseen)

def test_hand_computed_order_one_binary_example():
    model = NGramModel(alphabet_size=2, order=1, alpha=1.0).fit(BINARY)
    assert model.distribution([0]) == pytest.approx([0.2, 0.8])
    assert model.distribution([1]) == pytest.approx([0.5, 0.5])

    result = model.evaluate(BINARY)
    expected = (3 * -math.log2(0.8) + 4 * -math.log2(0.5)) / 7
    assert result.evaluated_symbols == 7
    assert result.cross_entropy_bits_per_symbol == pytest.approx(expected)
    # Context 1 has a 2-2 tie, broken towards symbol 0, so 2 of its 4 symbols hit.
    assert result.top1_accuracy == pytest.approx(5 / 7)
    assert result.unseen_context_fraction == 0.0

def test_unseen_context_falls_back_explicitly():
    uniform = NGramModel(alphabet_size=4, order=1, alpha=1.0).fit([0, 1, 0, 1])
    assert uniform.distribution([3]) == pytest.approx([0.25] * 4)

    unigram = NGramModel(alphabet_size=4, order=1, alpha=1.0, fallback="unigram").fit([0, 1, 0, 1])
    assert unigram.distribution([3]) == pytest.approx([2 / 7, 3 / 7, 1 / 7, 1 / 7])

    result = uniform.evaluate([3, 3, 3])
    assert result.unseen_context_fraction == 1.0
    assert result.cross_entropy_bits_per_symbol == pytest.approx(2.0)

def test_order_zero_equals_the_smoothed_frequency_baseline():
    sequence = [0, 1, 1, 2, 2, 2, 3]
    model = NGramModel(alphabet_size=4, order=0, alpha=1.0).fit(sequence)
    expected = [(sequence.count(symbol) + 1.0) / (len(sequence) + 4.0) for symbol in range(4)]
    assert model.distribution([]) == pytest.approx(expected)

    result = model.evaluate(sequence)
    manual = sum(-math.log2(expected[symbol]) for symbol in sequence) / len(sequence)
    assert result.cross_entropy_bits_per_symbol == pytest.approx(manual)

def test_fit_and_evaluate_are_deterministic():
    sequence = [random.Random(7).randrange(3) for _ in range(500)]
    first = NGramModel(alphabet_size=3, order=2, alpha=0.5).fit(sequence).evaluate(sequence)
    second = NGramModel(alphabet_size=3, order=2, alpha=0.5).fit(sequence).evaluate(sequence)
    assert first == second

def test_alpha_can_be_overridden_at_evaluation_time():
    model = NGramModel(alphabet_size=2, order=1, alpha=1.0).fit(BINARY)
    assert model.evaluate(BINARY, alpha=0.5) != model.evaluate(BINARY)
    assert model.distribution([0], alpha=0.5) == pytest.approx([1 / 8, 7 / 8])

def test_numpy_backend_agrees_with_the_pure_python_reference():
    rng = random.Random(11)
    train = [rng.randrange(5) for _ in range(400)]
    test = [rng.randrange(5) for _ in range(200)]
    for order in (0, 1, 2, 3):
        for fallback in ("uniform", "unigram"):
            reference = NGramModel(
                alphabet_size=5, order=order, alpha=0.3, fallback=fallback
            ).fit(train)
            accelerated = NGramModel(
                alphabet_size=5, order=order, alpha=0.3, fallback=fallback, use_numpy=True
            ).fit(train)
            expected = reference.evaluate(test)
            actual = accelerated.evaluate(test)
            assert actual.evaluated_symbols == expected.evaluated_symbols
            assert actual.cross_entropy_bits_per_symbol == pytest.approx(
                expected.cross_entropy_bits_per_symbol, abs=1e-9
            )
            assert actual.top1_accuracy == pytest.approx(expected.top1_accuracy, abs=1e-12)
            assert actual.unseen_context_fraction == pytest.approx(
                expected.unseen_context_fraction, abs=1e-12
            )
            if order > 0:
                context = test[:order]
                assert accelerated.distribution(context) == pytest.approx(
                    reference.distribution(context), abs=1e-12
                )
            assert accelerated.stored_contexts == reference.stored_contexts
            assert accelerated.stored_entries == reference.stored_entries

def test_context_ids_numpy_matches_the_pure_python_builder():
    rng = random.Random(3)
    sequence = [rng.randrange(7) for _ in range(300)]
    for order in (0, 1, 2, 5):
        expected = context_ids(sequence, order, 7)
        actual = context_ids_numpy(numpy.asarray(sequence), order, 7)
        assert actual.tolist() == expected

def test_model_size_and_counts_are_reported():
    model = NGramModel(alphabet_size=2, order=1, alpha=1.0).fit(BINARY)
    assert model.stored_contexts == 2
    assert model.stored_entries == 3
    assert model.size_bytes() > 0

def test_invalid_configuration_raises():
    with pytest.raises(ValueError):
        NGramModel(alphabet_size=1, order=1)
    with pytest.raises(ValueError):
        NGramModel(alphabet_size=2, order=-1)
    with pytest.raises(ValueError):
        NGramModel(alphabet_size=2, order=1, alpha=0.0)
    with pytest.raises(ValueError):
        NGramModel(alphabet_size=2, order=1, fallback="magic")
    with pytest.raises(ValueError):
        NGramModel(alphabet_size=2, order=1).fit(BINARY).distribution([0, 1])
    with pytest.raises(ValueError):
        NGramModel(alphabet_size=2, order=1).evaluate(BINARY)
    with pytest.raises(ValueError):
        NGramModel(alphabet_size=2, order=2).fit([0, 1])
    with pytest.raises(ValueError):
        ConditionalCounts(alphabet_size=2).fit([0, 0], [0, 5])
