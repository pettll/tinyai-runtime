import pytest
from tinyai import DecisionModel

def test_probabilities_sum_to_one():
    result = DecisionModel().predict("payment charged twice", ["billing", "technical", "sales"])
    assert abs(sum(result.probabilities.values()) - 1.0) < 1e-9

def test_choice_is_valid():
    result = DecisionModel().predict("payment", ["billing", "technical"])
    assert result.choice in {"billing", "technical"}
    assert 0.0 <= result.confidence <= 1.0

def test_empty_text_rejected():
    with pytest.raises(ValueError):
        DecisionModel().predict("", ["a"])

def test_whitespace_only_text_rejected():
    with pytest.raises(ValueError):
        DecisionModel().predict("   ", ["a"])

def test_empty_choices_rejected():
    with pytest.raises(ValueError):
        DecisionModel().predict("text", [])

def test_duplicate_choices_rejected():
    with pytest.raises(ValueError):
        DecisionModel().predict("text", ["a", "b", "a"])

def test_temperature_le_zero_rejected():
    with pytest.raises(ValueError):
        DecisionModel(temperature=0)
    with pytest.raises(ValueError):
        DecisionModel(temperature=-1.0)

def test_prediction_is_deterministic():
    model = DecisionModel()
    text = "billing issue"
    choices = ["billing", "sales", "technical"]
    result1 = model.predict(text, choices)
    result2 = model.predict(text, choices)
    assert result1.choice == result2.choice
    assert result1.probabilities == result2.probabilities
