import json

import pytest
from tinyai import ClincSplits, IntentExample, load_clinc150

LABELS = tuple(f"intent_{i:03d}" for i in range(150))


def _make_examples(label: str, count: int, prefix: str = "text"):
    return [[f"{prefix} {label} {i}", label] for i in range(count)]


def _valid_data(labels=LABELS, train_per_label=100):
    data = {
        "train": [],
        "val": [],
        "test": [],
        "oos_train": [["oos example 0", "oos"]],
        "oos_val": [["oos example 1", "oos"]],
        "oos_test": [["oos example 2", "oos"]],
    }
    for label in labels:
        data["train"].extend(_make_examples(label, train_per_label, prefix="train"))
        data["val"].extend(_make_examples(label, 1, prefix="val"))
        data["test"].extend(_make_examples(label, 1, prefix="test"))
    return data


def _write(tmp_path, data):
    path = tmp_path / "data_full.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return path


def test_load_valid_synthetic_dataset(tmp_path):
    data = _valid_data()
    path = _write(tmp_path, data)

    result = load_clinc150(path)

    assert isinstance(result, ClincSplits)
    assert result.labels == LABELS
    assert len(result.train) == 150 * 100
    assert len(result.validation) == 150
    assert len(result.test) == 150
    assert len(result.oos_train) == 1
    assert len(result.oos_validation) == 1
    assert len(result.oos_test) == 1
    assert result.train[0] == IntentExample(text="train intent_000 0", intent="intent_000")


def test_val_key_exposed_as_validation(tmp_path):
    data = _valid_data()
    path = _write(tmp_path, data)

    result = load_clinc150(path)

    assert not hasattr(result, "val")
    assert len(result.validation) == 150


def test_missing_top_level_key_raises(tmp_path):
    data = _valid_data()
    del data["oos_test"]
    path = _write(tmp_path, data)

    with pytest.raises(ValueError):
        load_clinc150(path)


def test_in_scope_example_labelled_oos_raises(tmp_path):
    data = _valid_data()
    data["train"].append(["mislabelled example", "oos"])
    path = _write(tmp_path, data)

    with pytest.raises(ValueError):
        load_clinc150(path)


def test_oos_example_not_labelled_oos_raises(tmp_path):
    data = _valid_data()
    data["oos_test"].append(["mislabelled oos example", "intent_000"])
    path = _write(tmp_path, data)

    with pytest.raises(ValueError):
        load_clinc150(path)


def test_unbalanced_train_split_raises(tmp_path):
    data = _valid_data()
    data["train"].append(["extra train example", "intent_000"])
    path = _write(tmp_path, data)

    with pytest.raises(ValueError):
        load_clinc150(path)


def test_invalid_json_raises(tmp_path):
    path = tmp_path / "data_full.json"
    with open(path, "w", encoding="utf-8") as f:
        f.write("{not valid json")

    with pytest.raises(ValueError):
        load_clinc150(path)


def test_wrong_number_of_labels_raises(tmp_path):
    data = _valid_data(labels=("intent_a", "intent_b"))
    path = _write(tmp_path, data)

    with pytest.raises(ValueError):
        load_clinc150(path)
