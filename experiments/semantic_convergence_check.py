"""EXPERIMENTAL diagnostic (disposable code, see experiments/README.md).

Step 3e, task 1. Step 3d locked ``l2 = 0`` for
``tinyai.semantic.BagOfWordsSoftmaxRegression`` on validation, then reported
test quality for a fit that **hit the 300-iteration cap with the objective
still falling** (see ``docs/research.md``, section 'Step 3d'). Every 3d quality
number is therefore a capped-optimisation number.

This script answers one narrow question before the 3e comparison is written:
**were 3d's numbers capped-early, or near-converged?** It refits the
**already-locked** configuration (``l2 = 0``, the same learning rate, momentum
and tolerance) with a ten-times-higher iteration cap and scores the test split
once, then refits at the original 300-iteration cap for a direct,
same-process, same-machine reference.

What this is NOT:

- It is **not** a new hyperparameter selection. The validation grid is not
  re-run and ``l2 = 0`` is not re-chosen; it was selected on validation in 3d
  and is simply trained for longer here.
- It is **not** a new benchmark. ``experiments/semantic_benchmark.py`` is
  untouched, and only one family and one configuration is evaluated.
- The iteration cap is a **diagnostic knob turned after seeing 3d's result**,
  which is stated plainly rather than presented as part of the locked protocol.
  Raising a cap on the basis of a convergence diagnostic (not of a test score)
  keeps the selection discipline intact, but the reader should see exactly
  where the line was drawn.

Cap choice: ``--max-iterations 3000``, ten times 3d's cap. It is a fixed
budget, not "however long it takes", because the L2 = 0 cross-entropy
objective on separable-ish bag-of-words features has no finite minimiser and
may never satisfy ``tolerance = 1e-7``. If 3000 steps still end on the cap,
that is itself the finding and is recorded as ``converged: false``. The
tolerance is left at the class default so the convergence test is the same test
3d used.

Usage: python experiments/semantic_convergence_check.py
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence
import argparse
import hashlib
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tinyai.datasets import ClincSplits, load_clinc150  # noqa: E402
from tinyai.metrics import Timer, peak_rss_bytes, runtime_info  # noqa: E402
from tinyai.semantic import (  # noqa: E402
    BagOfWordsSoftmaxRegression,
    accuracy,
    confidence_summary,
    macro_f1,
)

DEFAULT_CORPUS = Path("data/clinc150/data_full.json")
DEFAULT_OUT = Path("results")
#: The L2 strength selected on validation in step 3d. NOT re-selected here.
LOCKED_L2 = 0.0
#: Step 3d's iteration cap, refitted here as the reference configuration.
ORIGINAL_MAX_ITERATIONS = 300


def fit_and_score(
    splits: ClincSplits, max_iterations: int
) -> dict[str, object]:
    """Fit the locked configuration at one iteration cap and score test once."""
    rss_before = peak_rss_bytes()
    predictor = BagOfWordsSoftmaxRegression(
        l2=LOCKED_L2, max_iterations=max_iterations
    )
    with Timer() as training:
        predictor.fit(splits.train, splits.labels)
    rss_after = peak_rss_bytes()

    results = [predictor.predict(example.text) for example in splits.test]
    true_labels = [example.intent for example in splits.test]
    predicted = [result.choice for result in results]
    summary = confidence_summary(true_labels, results)
    history = predictor.loss_history

    return {
        "max_iterations": max_iterations,
        "l2": LOCKED_L2,
        "learning_rate": predictor.learning_rate,
        "momentum": predictor.momentum,
        "tolerance": predictor.tolerance,
        "iterations_run": predictor.iterations_run,
        "converged": predictor.converged,
        "first_objective": history[0] if history else None,
        "final_objective": history[-1] if history else None,
        "objective_improvement_last_step": (
            history[-2] - history[-1] if len(history) >= 2 else None
        ),
        "loss_history_every_50": [
            {"iteration": index, "objective": value}
            for index, value in enumerate(history)
            if index % 50 == 0 or index == len(history) - 1
        ],
        "training_seconds": training.elapsed_seconds,
        "training_examples": predictor.training_examples,
        "vocabulary_size": predictor.vocabulary_size,
        "stored_entries": predictor.stored_entries,
        "dense_parameter_count": predictor.dense_parameter_count,
        "model_size_bytes": predictor.size_bytes(),
        "dense_matrix_bytes": predictor.dense_matrix_bytes(),
        "test": {
            "split": "test",
            "examples": len(splits.test),
            "accuracy": accuracy(true_labels, predicted),
            "macro_f1": macro_f1(true_labels, predicted, splits.labels),
            "mean_confidence_correct": summary.mean_confidence_correct,
            "mean_confidence_incorrect": summary.mean_confidence_incorrect,
            "confidence_separation": summary.separation,
            "correct": summary.correct,
            "incorrect": summary.incorrect,
        },
        "peak_rss_bytes_before": rss_before,
        "peak_rss_bytes_after": rss_after,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=3000,
        help="raised iteration cap for the diagnostic refit (default 3000)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.corpus.exists():
        raise SystemExit(
            f"{args.corpus} not found; run `python scripts/fetch_clinc150.py` first"
        )
    splits = load_clinc150(args.corpus)

    raised = fit_and_score(splits, args.max_iterations)
    original = fit_and_score(splits, ORIGINAL_MAX_ITERATIONS)

    payload = {
        "experiment": "semantic_convergence_check",
        "step": "3e",
        "purpose": (
            "diagnostic refit of the step 3d locked configuration (l2 = 0) at a "
            "raised iteration cap, to establish whether 3d's quality numbers "
            "were capped-early or near-converged; not a new selection and not a "
            "new benchmark"
        ),
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "family": "bag_of_words_softmax_regression",
        "locked_l2": LOCKED_L2,
        "locked_l2_note": (
            "selected on validation in step 3d; not re-selected here. The "
            "validation grid is not re-run; only this one already-chosen "
            "configuration is trained for longer."
        ),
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
        },
        "split": "official CLINC150 train/val/test, unmodified",
        "backend": "numpy",
        "runtime": runtime_info().as_dict(),
        "raised_cap": raised,
        "original_cap": original,
        "deltas_raised_minus_original": {
            "test_accuracy": raised["test"]["accuracy"] - original["test"]["accuracy"],
            "test_macro_f1": raised["test"]["macro_f1"] - original["test"]["macro_f1"],
            "final_objective": raised["final_objective"] - original["final_objective"],
            "training_seconds": (
                raised["training_seconds"] - original["training_seconds"]
            ),
        },
        "final_peak_rss_bytes": peak_rss_bytes(),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = args.out / f"semantic_convergence_check-{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    header = (
        f"{'cap':>6} {'iters':>6} {'converged':>10} {'objective':>11} "
        f"{'accuracy':>9} {'macro-F1':>9} {'train s':>9}"
    )
    print(header)
    print("-" * len(header))
    for record in (original, raised):
        print(
            f"{record['max_iterations']:>6} "
            f"{record['iterations_run']:>6} "
            f"{str(record['converged']):>10} "
            f"{record['final_objective']:>11.6f} "
            f"{record['test']['accuracy']:>9.6f} "
            f"{record['test']['macro_f1']:>9.6f} "
            f"{record['training_seconds']:>9.3f}"
        )
    print(f"\nraw results: {out_path}")


if __name__ == "__main__":
    main()
