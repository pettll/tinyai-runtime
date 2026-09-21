from tinyai import DecisionModel

def test_probabilities_sum_to_one():
    result = DecisionModel().predict("payment charged twice", ["billing", "technical", "sales"])
    assert abs(sum(result.probabilities.values()) - 1.0) < 1e-9

def test_choice_is_valid():
    result = DecisionModel().predict("payment", ["billing", "technical"])
    assert result.choice in {"billing", "technical"}
    assert 0.0 <= result.confidence <= 1.0

def test_empty_text_rejected():
    try:
        DecisionModel().predict("", ["a"])
    except ValueError:
        return
    assert False
