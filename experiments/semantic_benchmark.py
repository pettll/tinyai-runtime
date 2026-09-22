"""EXPERIMENTAL research driver (disposable code, see experiments/README.md).

Question (decision gate for step 3c): can the predictor abstraction used for
byte prediction in steps 1, 2 and 2b carry a semantic prediction task -
P(intent | text) over the 150 CLINC150 intents - with a deliberately small,
CPU-oriented implementation behind it rather than an LLM?

Step 3c added the **first** predictor family; step 3d appends a **second**,
structurally different family behind the identical interface. Step 3e compares
them, and is not attempted here.

Novelty, stated plainly: multinomial naive Bayes over a bag of words with
additive smoothing is an established technique and nothing here claims it as
new. It is a baseline and a building block. What is under test is the
interface.

The driver deliberately evaluates a **list** of named predictor families, each
described by a factory and a hyperparameter grid, even though only one family
exists today. Adding the step 3d family is then a matter of appending one
``Family`` entry, not of redesigning the driver.

Discipline, inherited from steps 1 to 2b: the model is fitted on TRAIN only,
every tunable (here the smoothing alpha) is selected on VALIDATION only, and
TEST is scored once with the locked choice.

Scope limit: the out-of-scope (``oos_*``) portions of CLINC150 are excluded
entirely from this first baseline, as `docs/dataset-shortlist.md` allows for
step 3c. Only the 150 in-scope intents are fitted and scored.

Usage: python experiments/semantic_benchmark.py [--alpha-grid 0.01,0.1,1.0] ...
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence
import argparse
import hashlib
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tinyai.datasets import ClincSplits, IntentExample, load_clinc150  # noqa: E402
from tinyai.decision import DecisionResult  # noqa: E402
from tinyai.metrics import Timer, peak_rss_bytes, runtime_info  # noqa: E402
from tinyai.semantic import (  # noqa: E402
    BagOfWordsNaiveBayes,
    BagOfWordsSoftmaxRegression,
    accuracy,
    confidence_summary,
    macro_f1,
)

DEFAULT_CORPUS = Path("data/clinc150/data_full.json")
DEFAULT_ALPHA_GRID = (0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
DEFAULT_OUT = Path("results")
# The seed is recorded for completeness. Nothing in this driver is stochastic:
# fitting is a deterministic count, alpha selection is a deterministic argmax
# with a documented tie-break, and prediction is deterministic. The seed exists
# so that a later family which does sample has somewhere to read it from.
DEFAULT_SEED = 20250921
WARM_CALLS = 500


@dataclass(frozen=True)
class Family:
    """One predictor family, as the driver sees it.

    ``factory`` takes one hyperparameter value and returns an unfitted object
    exposing ``fit(examples, labels)`` and ``predict(text) -> DecisionResult``.
    Nothing else about the implementation is visible to the driver: that is the
    abstraction under test.
    """

    name: str
    description: str
    hyperparameter: str
    grid: tuple[float, ...]
    factory: Callable[[float], object]


def families(alpha_grid: tuple[float, ...], use_numpy: bool) -> list[Family]:
    """The predictor families to evaluate.

    Step 3c has exactly one entry. Step 3d appends a second here.
    """
    return [
        Family(
            name="bag_of_words_naive_bayes",
            description=(
                "Multinomial naive Bayes over lower-cased word counts with "
                "additive (Lidstone) smoothing. Established technique, used as "
                "a baseline."
            ),
            hyperparameter="alpha",
            grid=alpha_grid,
            factory=lambda alpha: BagOfWordsNaiveBayes(
                alpha=alpha, use_numpy=use_numpy
            ),
        ),
        Family(
            name="bag_of_words_softmax_regression",
            description=(
                "Multinomial (softmax) logistic regression over the same "
                "lower-cased word counts, trained from zero-initialised weights "
                "by full-batch gradient descent with heavy-ball momentum. "
                "Established technique, used as a structurally different second "
                "family. Requires numpy and ignores --no-numpy: it has no "
                "pure-Python path."
            ),
            hyperparameter="l2",
            grid=(0.0, 1e-6, 1e-5, 1e-4, 1e-3),
            factory=lambda l2: BagOfWordsSoftmaxRegression(l2=l2),
        ),
    ]


# -- evaluation --------------------------------------------------------------


@dataclass(frozen=True)
class SplitScore:
    split: str
    examples: int
    accuracy: float
    macro_f1: float
    mean_confidence_correct: float | None
    mean_confidence_incorrect: float | None
    confidence_separation: float | None

    def as_dict(self) -> dict[str, object]:
        return {
            "split": self.split,
            "examples": self.examples,
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "mean_confidence_correct": self.mean_confidence_correct,
            "mean_confidence_incorrect": self.mean_confidence_incorrect,
            "confidence_separation": self.confidence_separation,
        }


def score_split(
    predictor: object,
    split_name: str,
    examples: Sequence[IntentExample],
    labels: Sequence[str],
) -> tuple[SplitScore, list[DecisionResult]]:
    results = [predictor.predict(example.text) for example in examples]
    true_labels = [example.intent for example in examples]
    predicted = [result.choice for result in results]
    summary = confidence_summary(true_labels, results)
    score = SplitScore(
        split=split_name,
        examples=len(examples),
        accuracy=accuracy(true_labels, predicted),
        macro_f1=macro_f1(true_labels, predicted, labels),
        mean_confidence_correct=summary.mean_confidence_correct,
        mean_confidence_incorrect=summary.mean_confidence_incorrect,
        confidence_separation=summary.separation,
    )
    return score, results


def reference_baselines(
    train: Sequence[IntentExample],
    test: Sequence[IntentExample],
    labels: Sequence[str],
) -> dict[str, object]:
    """Baselines that any real predictor has to beat.

    ``random`` is the expected accuracy of a uniform guess over the label
    space. ``majority_class`` is the accuracy of always answering the most
    frequent TRAIN label (chosen on train, never on test, with ties broken
    towards the lexicographically smallest label), scored on test. CLINC150's
    splits are class-balanced, so these two are expected to be close; both are
    reported rather than assumed equal.
    """
    counts: dict[str, int] = {}
    for example in train:
        counts[example.intent] = counts.get(example.intent, 0) + 1
    majority = min(labels, key=lambda label: (-counts.get(label, 0), label))
    predicted = [majority] * len(test)
    true_labels = [example.intent for example in test]
    return {
        "random_accuracy": 1.0 / len(labels),
        "random_macro_f1_note": (
            "not computed analytically; a uniform random predictor's macro-F1 "
            "depends on the draw, so only its accuracy is reported"
        ),
        "majority_class_label": majority,
        "majority_class_train_count": counts.get(majority, 0),
        "majority_class_test_accuracy": accuracy(true_labels, predicted),
        "majority_class_test_macro_f1": macro_f1(true_labels, predicted, labels),
    }


def measure_latency(
    predictor: object, examples: Sequence[IntentExample]
) -> dict[str, float]:
    """Cold and warm single-query latency, plus batch throughput.

    ``cold`` is the first ``predict`` call made on this predictor after fitting
    (it is called before any other scoring, so nothing is warm yet). ``warm`` is
    the mean over ``WARM_CALLS`` repeated single calls. ``batch`` is the whole
    sequence scored back to back, which is what the accuracy numbers cost.
    """
    with Timer() as cold:
        predictor.predict(examples[0].text)
    cold_seconds = cold.elapsed_seconds

    texts = [example.text for example in examples]
    with Timer() as warm:
        for index in range(WARM_CALLS):
            predictor.predict(texts[index % len(texts)])
    warm_seconds = warm.elapsed_seconds / WARM_CALLS

    with Timer() as batch:
        for text in texts:
            predictor.predict(text)
    return {
        "cold_seconds_per_query": cold_seconds,
        "warm_seconds_per_query": warm_seconds,
        "batch_seconds": batch.elapsed_seconds,
        "batch_seconds_per_query": batch.elapsed_seconds / len(texts),
        "batch_queries_per_second": len(texts) / batch.elapsed_seconds,
        "warm_calls": WARM_CALLS,
    }


def evaluate_family(family: Family, splits: ClincSplits) -> dict[str, object]:
    labels = splits.labels
    selection: list[dict[str, object]] = []
    for value in family.grid:
        candidate = family.factory(value)
        candidate.fit(splits.train, labels)
        score, _ = score_split(candidate, "validation", splits.validation, labels)
        selection.append({family.hyperparameter: value, **score.as_dict()})

    # Validation minimum: highest validation accuracy, ties broken towards the
    # smaller hyperparameter value so the choice is deterministic.
    best = min(
        selection,
        key=lambda row: (-row["accuracy"], row[family.hyperparameter]),
    )
    chosen = best[family.hyperparameter]

    rss_before = peak_rss_bytes()
    predictor = family.factory(chosen)
    with Timer() as training:
        predictor.fit(splits.train, labels)
    latency = measure_latency(predictor, splits.test)
    test_score, _ = score_split(predictor, "test", splits.test, labels)
    validation_score, _ = score_split(
        predictor, "validation", splits.validation, labels
    )
    train_score, _ = score_split(predictor, "train", splits.train, labels)
    rss_after = peak_rss_bytes()

    return {
        "family": family.name,
        "description": family.description,
        "hyperparameter": family.hyperparameter,
        "grid": list(family.grid),
        "selected_value": chosen,
        "selection_rule": (
            "highest validation accuracy; ties broken towards the smaller value"
        ),
        "selected_on": "validation split only",
        "selection_table": selection,
        "training_seconds": training.elapsed_seconds,
        "training_examples": predictor.training_examples,
        "vocabulary_size": predictor.vocabulary_size,
        "label_count": len(labels),
        "stored_entries": predictor.stored_entries,
        "dense_parameter_count": predictor.dense_parameter_count,
        "model_size_bytes": predictor.size_bytes(),
        "dense_matrix_bytes": predictor.dense_matrix_bytes(),
        "latency": latency,
        "peak_rss_bytes_before": rss_before,
        "peak_rss_bytes_after": rss_after,
        "scores": {
            "train": train_score.as_dict(),
            "validation": validation_score.as_dict(),
            "test": test_score.as_dict(),
        },
    }


# -- plumbing ----------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_grid(text: str) -> tuple[float, ...]:
    values = tuple(float(part) for part in text.split(",") if part.strip())
    if not values:
        raise argparse.ArgumentTypeError("the grid must contain at least one value")
    if any(value <= 0.0 for value in values):
        raise argparse.ArgumentTypeError("every smoothing value must be > 0")
    return values


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument(
        "--alpha-grid",
        type=parse_grid,
        default=DEFAULT_ALPHA_GRID,
        help="comma-separated smoothing values, selected on validation only",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--no-numpy",
        action="store_true",
        help="use the pure-Python reference path instead of the numpy backend",
    )
    return parser.parse_args(argv)


def print_table(records: Sequence[dict[str, object]]) -> None:
    header = (
        f"{'family':<28} {'alpha':>6} {'acc':>7} {'macroF1':>8} "
        f"{'size KB':>9} {'train s':>8} {'warm ms':>8}"
    )
    print(header)
    print("-" * len(header))
    for record in records:
        test = record["scores"]["test"]
        print(
            f"{record['family']:<28} "
            f"{record['selected_value']:>6} "
            f"{test['accuracy']:>7.4f} "
            f"{test['macro_f1']:>8.4f} "
            f"{record['model_size_bytes'] / 1024:>9.1f} "
            f"{record['training_seconds']:>8.3f} "
            f"{record['latency']['warm_seconds_per_query'] * 1000:>8.3f}"
        )


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.corpus.exists():
        raise SystemExit(
            f"{args.corpus} not found; run `python scripts/fetch_clinc150.py` first"
        )
    splits = load_clinc150(args.corpus)

    records = [
        evaluate_family(family, splits)
        for family in families(tuple(args.alpha_grid), use_numpy=not args.no_numpy)
    ]

    payload = {
        "experiment": "semantic_benchmark",
        "step": "3d",
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "CLINC150",
            "path": str(args.corpus),
            "sha256": sha256_file(args.corpus),
            "file_bytes": args.corpus.stat().st_size,
            "licence": "CC BY 3.0 Unported (clinc/oos-eval distribution)",
            "train_examples": len(splits.train),
            "validation_examples": len(splits.validation),
            "test_examples": len(splits.test),
            "labels": len(splits.labels),
            "oos_excluded": True,
            "oos_exclusion_note": (
                "the oos_train/oos_val/oos_test portions are excluded entirely "
                "from step 3c; only the 150 in-scope intents are fitted and "
                "scored"
            ),
        },
        "split": "official CLINC150 train/val/test, unmodified",
        "seed": args.seed,
        "seed_note": "nothing in this driver is stochastic; the seed is recorded for provenance",
        "backend": "numpy" if not args.no_numpy else "pure-python",
        "discipline": (
            "fitted on train only; every hyperparameter selected on validation "
            "only; test scored once with the locked choice"
        ),
        "runtime": runtime_info().as_dict(),
        "baselines": reference_baselines(splits.train, splits.test, splits.labels),
        "families": records,
        "pending": (
            "step 3e (the cross-family comparison and the overall step 3 "
            "conclusion) is not attempted in this run"
        ),
        "final_peak_rss_bytes": peak_rss_bytes(),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = args.out / f"semantic_benchmark-{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print_table(records)
    baselines = payload["baselines"]
    print(
        f"\nbaselines: random {baselines['random_accuracy']:.6f} accuracy "
        f"(1/{len(splits.labels)}); majority class "
        f"{baselines['majority_class_label']!r} "
        f"{baselines['majority_class_test_accuracy']:.6f} accuracy, "
        f"{baselines['majority_class_test_macro_f1']:.6f} macro-F1"
    )
    print(f"raw results: {out_path}")


if __name__ == "__main__":
    main()
