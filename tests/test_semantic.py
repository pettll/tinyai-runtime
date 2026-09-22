"""Tests for tinyai.semantic: the naive Bayes intent predictor and its metrics.

Fixtures are tiny and synthetic, built in-file, following the style of
tests/test_datasets.py: no real data file, plain ``def test_...`` functions,
no classes. Also covers the step 3d ``BagOfWordsSoftmaxRegression`` predictor,
which is trained by gradient descent behind the same ``fit``/``predict``
interface.
"""
from __future__ import annotations

import pytest

from tinyai import (
    BagOfWordsNaiveBayes,
    BagOfWordsSoftmaxRegression,
    ConfidenceSummary,
    DecisionResult,
    IntentExample,
    accuracy,
    confidence_summary,
    macro_f1,
    tokenise,
)


def _examples(pairs: list[tuple[str, str]]) -> list[IntentExample]:
    """Build a list of IntentExample from (text, intent) pairs."""
    return [IntentExample(text=text, intent=intent) for text, intent in pairs]


def _five_label_examples() -> list[IntentExample]:
    # weather, food and travel have clearly distinguishing vocabulary; sport
    # and music each get only a couple of words, one of which is borrowed
    # from another label, so they are not cleanly separable.
    return _examples(
        [
            ("rain sun cloud rain", "weather"),
            ("sun wind rain", "weather"),
            ("pizza pasta bread", "food"),
            ("bread cheese pizza", "food"),
            ("flight hotel airport", "travel"),
            ("airport hotel flight", "travel"),
            ("ball game rain", "sport"),
            ("song tune pizza", "music"),
        ]
    )


def _five_label_model() -> BagOfWordsNaiveBayes:
    labels = ("weather", "food", "travel", "sport", "music")
    return BagOfWordsNaiveBayes().fit(_five_label_examples(), labels)


def _three_label_examples() -> list[IntentExample]:
    return _examples(
        [
            ("rain sun cloud", "weather"),
            ("sun wind rain", "weather"),
            ("cloud rain wind", "weather"),
            ("pizza pasta bread", "food"),
            ("bread cheese pizza", "food"),
            ("pasta bread cheese", "food"),
            ("flight hotel airport", "travel"),
            ("hotel airport flight", "travel"),
            ("airport flight hotel", "travel"),
        ]
    )


def _three_label_model() -> BagOfWordsNaiveBayes:
    labels = ("weather", "food", "travel")
    return BagOfWordsNaiveBayes().fit(_three_label_examples(), labels)


# -- 1, 2: probabilities cover the full label set, sum to 1, all positive ---


def test_probabilities_cover_full_label_set_and_sum_to_one():
    model = _five_label_model()
    result = model.predict("rain and cloud today")
    assert set(result.probabilities) == set(model.labels)
    assert sum(result.probabilities.values()) == pytest.approx(1.0, abs=1e-12)


def test_probabilities_all_strictly_positive():
    model = _five_label_model()
    result = model.predict("rain and cloud today")
    for probability in result.probabilities.values():
        assert probability > 0.0


# -- 3: choice is the argmax, confidence is probabilities[choice] -----------


def test_choice_is_argmax_and_confidence_matches():
    model = _three_label_model()
    result = model.predict("rain and pizza and a flight")
    # Ties are broken towards the lexicographically smallest label (see the
    # class docstring), so the expected argmax must apply the same rule.
    best_label = min(
        result.probabilities, key=lambda label: (-result.probabilities[label], label)
    )
    assert result.choice == best_label
    assert result.confidence == result.probabilities[result.choice]


# -- 4: determinism -----------------------------------------------------


def test_fit_predict_is_deterministic_across_instances():
    labels = ("weather", "food", "travel")
    examples = _three_label_examples()
    model_a = BagOfWordsNaiveBayes().fit(examples, labels)
    model_b = BagOfWordsNaiveBayes().fit(examples, labels)
    result_a = model_a.predict("rain sun flight")
    result_b = model_b.predict("rain sun flight")
    assert result_a.choice == result_b.choice
    assert result_a.probabilities == result_b.probabilities


def test_predict_is_deterministic_on_repeated_calls():
    model = _three_label_model()
    first = model.predict("rain sun flight")
    second = model.predict("rain sun flight")
    assert first.choice == second.choice
    assert first.probabilities == second.probabilities


# -- 5: the model actually learns ----------------------------------------


def test_model_predicts_correct_label_for_each_of_three_labels():
    model = _three_label_model()
    assert model.predict("rain sun cloud").choice == "weather"
    assert model.predict("pizza pasta bread").choice == "food"
    assert model.predict("flight hotel airport").choice == "travel"


# -- 6: macro_f1 hand-computed --------------------------------------------


def test_macro_f1_hand_computed_example():
    labels = ("A", "B", "C", "D")
    #   index  true  pred
    #   0      A     A      -> TP for A
    #   1      A     B      -> FN for A, FP for B
    #   2      B     B      -> TP for B
    #   3      C     B      -> FN for C, FP for B
    # D never appears as true or predicted.
    true_labels = ["A", "A", "B", "C"]
    predicted_labels = ["A", "B", "B", "B"]

    # A: TP=1, predicted_count=1, actual_count=2
    #    precision = 1/1 = 1, recall = 1/2 = 0.5
    #    F1 = 2 * 1 * 0.5 / (1 + 0.5) = 1 / 1.5 = 2/3
    # B: TP=1, predicted_count=3 (indices 1, 2, 3), actual_count=1
    #    precision = 1/3, recall = 1/1 = 1
    #    F1 = 2 * (1/3) * 1 / (1/3 + 1) = (2/3) / (4/3) = 1/2
    # C: TP=0, predicted_count=0, actual_count=1
    #    precision = 0 (predicted_count == 0), recall = 0/1 = 0 -> F1 = 0
    # D: TP=0, predicted_count=0, actual_count=0 -> F1 = 0 (never appears)
    f1_a = 2 * (1 / 1) * (1 / 2) / ((1 / 1) + (1 / 2))
    f1_b = 2 * (1 / 3) * (1 / 1) / ((1 / 3) + (1 / 1))
    f1_c = 0.0
    f1_d = 0.0
    expected = (f1_a + f1_b + f1_c + f1_d) / 4

    assert macro_f1(true_labels, predicted_labels, labels) == pytest.approx(
        expected, abs=1e-12
    )


def test_macro_f1_perfect_and_completely_wrong():
    labels = ("A", "B", "C")
    true_labels = ["A", "B", "C"]

    perfect = macro_f1(true_labels, true_labels, labels)
    assert perfect == pytest.approx(1.0, abs=1e-12)

    # Rotate predictions so no prediction ever matches the truth: every
    # label's precision and recall are both 0, so every per-label F1 is 0.
    wrong_predictions = ["B", "C", "A"]
    wrong = macro_f1(true_labels, wrong_predictions, labels)
    assert wrong == pytest.approx(0.0, abs=1e-12)


def test_macro_f1_raises_on_invalid_input():
    with pytest.raises(ValueError):
        macro_f1(["A", "B"], ["A"], ("A", "B"))
    with pytest.raises(ValueError):
        macro_f1(["A"], ["A"], ())
    with pytest.raises(ValueError):
        macro_f1(["A"], ["A"], ("A", "A"))


# -- 9: accuracy hand-computed ---------------------------------------------


def test_accuracy_hand_computed_example():
    true_labels = ["A", "B", "A", "C", "B"]
    predicted_labels = ["A", "A", "A", "C", "C"]
    # matches: index 0 (A==A), index 2 (A==A), index 3 (C==C) -> 3 correct
    # mismatches: index 1 (B vs A), index 4 (B vs C) -> 2 incorrect
    # accuracy = 3 / 5
    expected = 3 / 5
    assert accuracy(true_labels, predicted_labels) == pytest.approx(expected, abs=1e-12)


def test_accuracy_raises_on_invalid_input():
    with pytest.raises(ValueError):
        accuracy(["A", "B"], ["A"])
    with pytest.raises(ValueError):
        accuracy([], [])


# -- 10: pure-Python and numpy backends agree ------------------------------


def test_numpy_and_python_backends_agree():
    pytest.importorskip("numpy")
    labels = ("weather", "food", "travel")
    examples = _three_label_examples()
    python_model = BagOfWordsNaiveBayes(alpha=0.7).fit(examples, labels)
    numpy_model = BagOfWordsNaiveBayes(alpha=0.7, use_numpy=True).fit(examples, labels)

    texts = [
        "rain rain sun",  # repeated word
        "bread unknownword pizza",  # word not in training vocabulary
        "hotel airport flight",
        "???",  # no word tokens at all
    ]
    for text in texts:
        python_result = python_model.predict(text)
        numpy_result = numpy_model.predict(text)
        assert numpy_result.choice == python_result.choice
        for label in labels:
            assert numpy_result.probabilities[label] == pytest.approx(
                python_result.probabilities[label], rel=1e-12
            )


# -- 11: predict before fit --------------------------------------------


def test_predict_before_fit_raises():
    model = BagOfWordsNaiveBayes()
    with pytest.raises(ValueError, match="fit"):
        model.predict("hello")

    try:
        import numpy  # noqa: F401
    except ImportError:
        return
    numpy_model = BagOfWordsNaiveBayes(use_numpy=True)
    with pytest.raises(ValueError, match="fit"):
        numpy_model.predict("hello")


# -- 12: fit on empty examples -------------------------------------------


def test_fit_raises_on_empty_examples():
    with pytest.raises(ValueError):
        BagOfWordsNaiveBayes().fit([], ("A", "B"))


# -- 13: fit with a label that has zero training examples -----------------


def test_fit_raises_when_a_label_has_no_examples():
    examples = _examples([("word one", "A"), ("word two", "B")])
    with pytest.raises(ValueError):
        BagOfWordsNaiveBayes().fit(examples, ("A", "B", "C"))


# -- 14: fit raises on empty labels, duplicate labels, unknown intent -----


def test_fit_raises_on_bad_label_space():
    examples = _examples([("word one", "A"), ("word two", "B")])

    with pytest.raises(ValueError):
        BagOfWordsNaiveBayes().fit(examples, ())

    with pytest.raises(ValueError):
        BagOfWordsNaiveBayes().fit(examples, ("A", "A"))

    bad_examples = _examples([("word one", "Z")])
    with pytest.raises(ValueError):
        BagOfWordsNaiveBayes().fit(bad_examples, ("A", "B"))


# -- 15: __init__ raises on alpha <= 0 -------------------------------------


def test_init_raises_on_non_positive_alpha():
    with pytest.raises(ValueError):
        BagOfWordsNaiveBayes(alpha=0.0)
    with pytest.raises(ValueError):
        BagOfWordsNaiveBayes(alpha=-1.0)


# -- 16: predict raises on empty / whitespace-only text --------------------


def test_predict_raises_on_empty_or_blank_text():
    model = _three_label_model()
    with pytest.raises(ValueError):
        model.predict("")
    with pytest.raises(ValueError):
        model.predict("   ")


# -- 17: a text with no word tokens returns the class prior ---------------


def test_predict_with_no_tokens_returns_class_prior():
    examples = _examples(
        [
            ("alpha beta", "A"),
            ("gamma delta", "A"),
            ("epsilon zeta", "A"),
            ("eta theta", "B"),
            ("iota kappa", "C"),
        ]
    )
    model = BagOfWordsNaiveBayes().fit(examples, ("A", "B", "C"))
    result = model.predict("???")
    assert result.probabilities["A"] == pytest.approx(3 / 5, abs=1e-12)
    assert result.probabilities["B"] == pytest.approx(1 / 5, abs=1e-12)
    assert result.probabilities["C"] == pytest.approx(1 / 5, abs=1e-12)


# -- 18: tokenise behaviour -------------------------------------------------


def test_tokenise_lower_cases_splits_and_keeps_digits_and_repeats():
    tokens = tokenise("Hello, World! 123 test-case 007 hello")
    assert tokens == ["hello", "world", "123", "test", "case", "007", "hello"]


# -- 19: introspection -------------------------------------------------


def test_introspection_before_and_after_fit():
    model = BagOfWordsNaiveBayes()
    assert model.is_fitted is False
    assert model.size_bytes() == 0

    examples = _examples(
        [
            ("rain sun", "weather"),
            ("sun cloud", "weather"),
            ("pizza pasta", "food"),
        ]
    )
    model.fit(examples, ("weather", "food"))

    # distinct tokens across all training texts: rain, sun, cloud, pizza, pasta
    assert model.is_fitted is True
    assert model.labels == ("weather", "food")
    assert model.vocabulary_size == 5
    assert model.training_examples == 3
    assert model.stored_entries > 0
    assert model.stored_entries <= model.dense_parameter_count
    assert model.size_bytes() > 0


# -- 20: confidence_summary -------------------------------------------


def test_confidence_summary_hand_computed():
    true_labels = ["A", "B", "B", "B"]
    results = [
        DecisionResult("A", {"A": 0.9, "B": 0.1}),  # correct, confidence 0.9
        DecisionResult("A", {"A": 0.6, "B": 0.4}),  # incorrect, confidence 0.6
        DecisionResult("B", {"A": 0.3, "B": 0.7}),  # correct, confidence 0.7
        DecisionResult("A", {"A": 0.55, "B": 0.45}),  # incorrect, confidence 0.55
    ]
    # correct confidences: 0.9, 0.7 -> mean = 0.8
    # incorrect confidences: 0.6, 0.55 -> mean = 0.575
    # separation = 0.8 - 0.575 = 0.225
    summary = confidence_summary(true_labels, results)
    assert isinstance(summary, ConfidenceSummary)
    assert summary.mean_confidence_correct == pytest.approx(0.8, abs=1e-12)
    assert summary.mean_confidence_incorrect == pytest.approx(0.575, abs=1e-12)
    assert summary.correct == 2
    assert summary.incorrect == 2
    assert summary.separation == pytest.approx(0.225, abs=1e-12)


def test_confidence_summary_all_correct_has_no_incorrect_side():
    true_labels = ["A", "B"]
    results = [
        DecisionResult("A", {"A": 0.9, "B": 0.1}),
        DecisionResult("B", {"A": 0.2, "B": 0.8}),
    ]
    summary = confidence_summary(true_labels, results)
    assert summary.mean_confidence_correct == pytest.approx((0.9 + 0.8) / 2, abs=1e-12)
    assert summary.mean_confidence_incorrect is None
    assert summary.correct == 2
    assert summary.incorrect == 0
    assert summary.separation is None


# -- 21, 22: softmax probabilities cover the full label set, sum to 1, positive


def test_softmax_probabilities_cover_full_label_set_and_sum_to_one():
    pytest.importorskip("numpy")
    labels = ("weather", "food", "travel")
    model = BagOfWordsSoftmaxRegression().fit(_three_label_examples(), labels)
    result = model.predict("rain and cloud today")
    assert set(result.probabilities) == set(labels)
    # Observed sum is 0.9999999999999999 (floating point), hence approx.
    assert sum(result.probabilities.values()) == pytest.approx(1.0, abs=1e-12)


def test_softmax_probabilities_all_strictly_positive():
    pytest.importorskip("numpy")
    labels = ("weather", "food", "travel")
    model = BagOfWordsSoftmaxRegression().fit(_three_label_examples(), labels)
    result = model.predict("rain and cloud today")
    for probability in result.probabilities.values():
        assert probability > 0.0


# -- 23, 24: softmax determinism ---------------------------------------------


def test_softmax_fit_predict_is_deterministic_across_instances():
    pytest.importorskip("numpy")
    labels = ("weather", "food", "travel")
    examples = _three_label_examples()
    model_a = BagOfWordsSoftmaxRegression().fit(examples, labels)
    model_b = BagOfWordsSoftmaxRegression().fit(examples, labels)
    result_a = model_a.predict("rain sun flight")
    result_b = model_b.predict("rain sun flight")
    assert result_a.choice == result_b.choice
    assert result_a.probabilities == result_b.probabilities
    assert model_a.loss_history == model_b.loss_history
    assert model_a.iterations_run == model_b.iterations_run


def test_softmax_predict_is_deterministic_on_repeated_calls():
    pytest.importorskip("numpy")
    labels = ("weather", "food", "travel")
    model = BagOfWordsSoftmaxRegression().fit(_three_label_examples(), labels)
    first = model.predict("rain sun flight")
    second = model.predict("rain sun flight")
    assert first.choice == second.choice
    assert first.probabilities == second.probabilities


# -- 25: softmax predict before fit ------------------------------------------


def test_softmax_predict_before_fit_raises():
    pytest.importorskip("numpy")
    model = BagOfWordsSoftmaxRegression()
    with pytest.raises(ValueError, match="fit"):
        model.predict("hello")


# -- 26, 27, 28: softmax actually learns and separates -----------------------


def test_softmax_separates_a_trivially_separable_tiny_dataset():
    pytest.importorskip("numpy")
    labels = ("weather", "food", "travel")
    examples = _three_label_examples()
    model = BagOfWordsSoftmaxRegression().fit(examples, labels)
    for example in examples:
        assert model.predict(example.text).choice == example.intent
    assert model.converged is True
    assert model.loss_history[-1] < model.loss_history[0]


def test_softmax_loss_falls_at_every_step_until_convergence_stops_it():
    """The objective falls at every step except the one that ends training.

    Heavy-ball momentum gives no per-iteration descent guarantee, so strict
    monotonicity over the whole history is NOT asserted: it is not a property
    the optimiser promises. The observed behaviour on this fixture is a strict
    decrease at every step but the last, where the objective ticks back up by
    roughly 6e-6 and the convergence test fires precisely because the
    improvement stopped being positive. That is what is asserted here.
    """
    pytest.importorskip("numpy")
    labels = ("weather", "food", "travel")
    model = BagOfWordsSoftmaxRegression().fit(_three_label_examples(), labels)
    history = model.loss_history
    assert len(history) >= 2
    # Every step except the final one strictly decreases the objective.
    for index in range(len(history) - 2):
        assert history[index + 1] < history[index]
    # Training stopped on the tolerance test, not on the iteration cap, and the
    # objective fell by more than two orders of magnitude overall.
    assert model.converged is True
    assert history[-1] < history[0] / 100.0


def test_softmax_beats_uniform_prior_on_held_in_data():
    pytest.importorskip("numpy")
    labels = ("weather", "food", "travel")
    examples = _three_label_examples()
    model = BagOfWordsSoftmaxRegression().fit(examples, labels)
    for example in examples:
        probability = model.predict(example.text).probabilities[example.intent]
        assert probability > 1 / 3


# -- 29: __init__ rejects bad hyperparameters --------------------------------


def test_softmax_init_rejects_bad_hyperparameters():
    pytest.importorskip("numpy")
    with pytest.raises(ValueError):
        BagOfWordsSoftmaxRegression(l2=-1.0)
    with pytest.raises(ValueError):
        BagOfWordsSoftmaxRegression(learning_rate=0.0)
    with pytest.raises(ValueError):
        BagOfWordsSoftmaxRegression(learning_rate=-1.0)
    with pytest.raises(ValueError):
        BagOfWordsSoftmaxRegression(max_iterations=0)
    with pytest.raises(ValueError):
        BagOfWordsSoftmaxRegression(tolerance=-1.0)
    with pytest.raises(ValueError):
        BagOfWordsSoftmaxRegression(momentum=1.0)
    with pytest.raises(ValueError):
        BagOfWordsSoftmaxRegression(momentum=-0.1)
    with pytest.raises(ValueError):
        BagOfWordsSoftmaxRegression(use_numpy=False)


def test_softmax_accepts_zero_l2():
    pytest.importorskip("numpy")
    labels = ("weather", "food", "travel")
    model = BagOfWordsSoftmaxRegression(l2=0.0)
    model.fit(_three_label_examples(), labels)
    assert model.is_fitted is True


# -- 30: softmax fit raises on bad input --------------------------------------


def test_softmax_fit_raises_on_bad_input():
    pytest.importorskip("numpy")
    with pytest.raises(ValueError):
        BagOfWordsSoftmaxRegression().fit([], ("A", "B"))

    with pytest.raises(ValueError):
        BagOfWordsSoftmaxRegression().fit(_examples([("word one", "A")]), ())

    with pytest.raises(ValueError):
        BagOfWordsSoftmaxRegression().fit(
            _examples([("word one", "A"), ("word two", "B")]), ("A", "A")
        )

    with pytest.raises(ValueError):
        BagOfWordsSoftmaxRegression().fit(
            _examples([("word one", "Z")]), ("A", "B")
        )

    with pytest.raises(ValueError):
        BagOfWordsSoftmaxRegression().fit(
            _examples([("word one", "A"), ("word two", "B")]), ("A", "B", "C")
        )


# -- 31: softmax predict raises on empty / whitespace-only text --------------


def test_softmax_predict_raises_on_empty_or_blank_text():
    pytest.importorskip("numpy")
    labels = ("weather", "food", "travel")
    model = BagOfWordsSoftmaxRegression().fit(_three_label_examples(), labels)
    with pytest.raises(ValueError):
        model.predict("")
    with pytest.raises(ValueError):
        model.predict("   ")


# -- 32: softmax introspection before and after fit ---------------------------


def test_softmax_introspection_before_and_after_fit():
    pytest.importorskip("numpy")
    model = BagOfWordsSoftmaxRegression()
    assert model.is_fitted is False
    assert model.size_bytes() == 0
    assert model.dense_matrix_bytes() == 0
    assert model.stored_entries == 0

    examples = _examples(
        [
            ("rain sun", "weather"),
            ("sun cloud", "weather"),
            ("pizza pasta", "food"),
        ]
    )
    model.fit(examples, ("weather", "food"))

    # distinct tokens across all training texts: rain, sun, cloud, pizza, pasta
    assert model.is_fitted is True
    assert model.labels == ("weather", "food")
    assert model.vocabulary_size == 5
    assert model.training_examples == 3
    assert model.dense_parameter_count == 5 * 2
    assert model.stored_entries == 5 * 2 + 2
    assert model.dense_matrix_bytes() == 5 * 2 * 8
    assert model.size_bytes() > model.dense_matrix_bytes()


# -- 33: softmax uses the same tokeniser as naive Bayes -----------------------


def test_softmax_uses_the_same_tokeniser_as_naive_bayes():
    pytest.importorskip("numpy")
    labels = ("weather", "food", "travel")
    examples = _three_label_examples()
    softmax_model = BagOfWordsSoftmaxRegression().fit(examples, labels)
    naive_bayes_model = BagOfWordsNaiveBayes().fit(examples, labels)
    assert softmax_model.vocabulary_size == naive_bayes_model.vocabulary_size
    assert softmax_model.labels == naive_bayes_model.labels
