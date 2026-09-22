from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path

OOS_LABEL = "oos"

# The top-level keys expected in data_full.json, mapped to the ClincSplits
# field that holds them. "val" is renamed to "validation" to match this
# project's naming (see docs/research.md, which uses "validation" throughout).
_IN_SCOPE_KEYS = {"train": "train", "val": "validation", "test": "test"}
_OOS_KEYS = {
    "oos_train": "oos_train",
    "oos_val": "oos_validation",
    "oos_test": "oos_test",
}


@dataclass(frozen=True)
class IntentExample:
    text: str
    intent: str


@dataclass(frozen=True)
class ClincSplits:
    train: tuple[IntentExample, ...]
    validation: tuple[IntentExample, ...]
    test: tuple[IntentExample, ...]
    oos_train: tuple[IntentExample, ...]
    oos_validation: tuple[IntentExample, ...]
    oos_test: tuple[IntentExample, ...]
    labels: tuple[str, ...]  # the 150 in-scope intent labels, sorted


def _parse_examples(raw: object, split_name: str) -> tuple[IntentExample, ...]:
    if not isinstance(raw, list):
        raise ValueError(f"split {split_name!r} must be a list")
    examples = []
    for item in raw:
        if (
            not isinstance(item, list)
            or len(item) != 2
            or not isinstance(item[0], str)
            or not isinstance(item[1], str)
        ):
            raise ValueError(
                f"split {split_name!r} must contain [text, intent] pairs, "
                f"found {item!r}"
            )
        examples.append(IntentExample(text=item[0], intent=item[1]))
    return tuple(examples)


def load_clinc150(path: str | Path) -> ClincSplits:
    """Load and validate the CLINC150 data_full.json file.

    Renames the source's "val" split to "validation" to match this
    project's naming (see docs/research.md, which uses "validation"
    throughout). Raises ValueError with a clear message if:
    - the file is not valid JSON or is missing an expected top-level key
    - the in-scope splits (train, validation, test) do not contain
      exactly 150 distinct intent labels in total
    - any in-scope example has the label "oos"
    - any oos_* example does NOT have the label "oos"
    - the train split is not balanced (not exactly 100 examples per label)

    Does not raise on anything not listed above. In particular, this does
    not attempt to verify that splits are disjoint by text, since that
    cannot be checked from this file alone.
    """
    path = Path(path)
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from e

    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a JSON object at the top level")

    for key in (*_IN_SCOPE_KEYS, *_OOS_KEYS):
        if key not in raw:
            raise ValueError(f"{path} is missing expected top-level key {key!r}")

    splits: dict[str, tuple[IntentExample, ...]] = {}
    for source_key, field_name in {**_IN_SCOPE_KEYS, **_OOS_KEYS}.items():
        splits[field_name] = _parse_examples(raw[source_key], source_key)

    in_scope = splits["train"] + splits["validation"] + splits["test"]
    labels = sorted({example.intent for example in in_scope})
    if len(labels) != 150:
        raise ValueError(
            f"in-scope splits must contain exactly 150 distinct intent labels, "
            f"found {len(labels)}"
        )

    for example in in_scope:
        if example.intent == OOS_LABEL:
            raise ValueError(
                f"in-scope example has the out-of-scope label {OOS_LABEL!r}: "
                f"{example.text!r}"
            )

    oos_examples = splits["oos_train"] + splits["oos_validation"] + splits["oos_test"]
    for example in oos_examples:
        if example.intent != OOS_LABEL:
            raise ValueError(
                f"out-of-scope example does not have the label {OOS_LABEL!r}: "
                f"{example.text!r} has intent {example.intent!r}"
            )

    counts: dict[str, int] = {}
    for example in splits["train"]:
        counts[example.intent] = counts.get(example.intent, 0) + 1
    unbalanced = {label: count for label, count in counts.items() if count != 100}
    if unbalanced:
        raise ValueError(
            f"train split is not balanced: expected exactly 100 examples per "
            f"label, found {unbalanced}"
        )

    return ClincSplits(
        train=splits["train"],
        validation=splits["validation"],
        test=splits["test"],
        oos_train=splits["oos_train"],
        oos_validation=splits["oos_validation"],
        oos_test=splits["oos_test"],
        labels=tuple(labels),
    )
