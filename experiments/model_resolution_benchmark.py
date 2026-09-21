"""EXPERIMENTAL research driver (disposable code, see experiments/README.md).

Question (decision gate for step 2b): can a runtime choose predictive
COMPLEXITY dynamically inside one representation (bytes), and does that move
the quality versus compute frontier?

Step 2 showed the entropy gate works but that bits were the wrong escalation
target: a byte N=4 plus byte N=3 mixture (2.4138 bits/byte) beat every bit
cascade. Step 2b therefore keeps the alphabet fixed at 256 and varies the
model: order 2 to order 6 count models, gated escalation between them, and
linear pools with global or context-dependent weights.

None of the prediction techniques here are new. Variable-order back-off and
linear pooling of several orders are established (PPM, context mixing,
variable-order Markov models). They are used as baselines and building blocks;
the object under test is the runtime abstraction, not the algorithm.

Setup is exactly step 1's and step 2's: enwik8 bytes 1,000,000 to 9,000,000,
contiguous 80/10/10 split. Every smoothing alpha, threshold, direction and
weight vector is chosen on the validation split; test is evaluated once.

Cost accounting: every byte model is one sequential step, so steps per byte no
longer discriminates. The reported compute axes are model lookups per byte,
measured CPU seconds per MB with the gate-signal cost and the mixing cost
itemised, peak RSS and model size.

Usage: python experiments/model_resolution_benchmark.py [--corpus data/enwik8]
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import argparse
import gc
import hashlib
import json
import math
import random
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tinyai import hierarchy  # noqa: E402
from tinyai.metrics import peak_rss_bytes, runtime_info  # noqa: E402
from tinyai.ngram import ConditionalCounts, context_ids_numpy  # noqa: E402

DEFAULT_SLICE_BYTES = 8_000_000
DEFAULT_SLICE_OFFSET = 1_000_000
TRAIN_FRACTION = 0.8
VALIDATION_FRACTION = 0.1
ALPHA_GRID = (0.001, 0.01, 0.05, 0.1, 0.5, 1.0)

ORDERS = (2, 3, 4, 5, 6)
BASE_ORDER = 4
LEAD_BYTES = max(ORDERS)
EVAL_CHUNK_BYTES = 16_384

# Gate signals, all read from the base (N=4) model or from a free seen-check on
# the higher-order model. "full_entropy" and "top_probability" need the dense
# 256-value distribution, which step 2 measured as roughly the cost of the
# prediction itself; the other four do not.
GATE_SIGNALS = (
    "seen_only",
    "base_total",
    "base_distinct",
    "base_sparse_entropy",
    "full_entropy",
    "top_probability",
)
DENSE_SIGNALS = ("full_entropy", "top_probability")
QUANTILE_GRID = tuple(round(value, 4) for value in np.linspace(0.0, 1.0, 21))
# Budget rule (kept distinct from the validation minimum, as in step 2): the
# smallest escalation rate on validation that keeps this share of the gain that
# always-escalate buys over the base model.
GAIN_RETENTION_TARGET = 0.90

# Context-dependent weight tables. Few bins and a minimum bin population, so a
# bin cannot be fitted on a handful of observations.
TOTAL_QUANTILE_BINS = 4
ENTROPY_QUANTILE_BINS = 8
MIN_BIN_COUNT = 5_000

STEP1_EXPECTED = {3: 2.6849, 4: 2.5282, 5: 2.6139}
SINGLE_CALL_SAMPLES = 300


@dataclass
class Split:
    offset: int
    size: int
    train_end: int
    validation_end: int

    @property
    def train_range(self) -> tuple[int, int]:
        return (self.offset, self.offset + self.train_end)

    @property
    def validation_range(self) -> tuple[int, int]:
        return (self.offset + self.train_end, self.offset + self.validation_end)

    @property
    def test_range(self) -> tuple[int, int]:
        return (self.offset + self.validation_end, self.offset + self.size)

    def as_dict(self) -> dict[str, object]:
        return {
            "slice_offset": self.offset,
            "slice_size": self.size,
            "train_bytes": self.train_range,
            "validation_bytes": self.validation_range,
            "test_bytes": self.test_range,
        }


@dataclass
class PassArrays:
    """Per-byte quantities for one split, all aligned to the same byte set."""

    evaluated_bytes: int
    probabilities: dict[int, np.ndarray]
    losses: dict[int, np.ndarray]
    signals: dict[str, np.ndarray]
    seen: dict[int, np.ndarray]
    seconds: dict[str, float] = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_slice(path: Path, offset: int, size: int) -> bytes:
    file_size = path.stat().st_size
    if offset < 0 or size <= 0 or offset + size > file_size:
        raise ValueError(f"slice [{offset}, {offset + size}) does not fit in {path}")
    with path.open("rb") as handle:
        handle.seek(offset)
        data = handle.read(size)
    if len(data) != size:
        raise ValueError("short read from corpus")
    return data


def build_split(offset: int, size: int) -> Split:
    train_end = int(size * TRAIN_FRACTION)
    validation_end = train_end + int(size * VALIDATION_FRACTION)
    return Split(offset=offset, size=size, train_end=train_end, validation_end=validation_end)


# -- model fitting ----------------------------------------------------------


def fit_byte_model(train: np.ndarray, order: int, fallback: str) -> ConditionalCounts:
    contexts = context_ids_numpy(train, order, 256)
    symbols = train[order:].astype(np.int64)
    model = ConditionalCounts(alphabet_size=256, fallback=fallback, use_numpy=True)
    model.fit(contexts, symbols)
    del contexts, symbols
    gc.collect()
    return model


def select_alpha(
    model: ConditionalCounts, contexts: np.ndarray, symbols: np.ndarray
) -> tuple[float, dict[str, float]]:
    scores = {
        str(alpha): model.evaluate(contexts, symbols, alpha=alpha).cross_entropy_bits_per_symbol
        for alpha in ALPHA_GRID
    }
    best = min(ALPHA_GRID, key=lambda alpha: (scores[str(alpha)], alpha))
    return best, scores


# -- the held-out pass ------------------------------------------------------


def run_pass(
    values: np.ndarray, models: dict[int, ConditionalCounts], alphas: dict[int, float]
) -> PassArrays:
    """Chunked evaluation of one split. Returns per-byte arrays, not aggregates.

    Every timing bucket is measured separately so a variant's CPU cost can be
    composed honestly from exactly the parts it uses. In particular the gate
    signals are timed apart from the predictions they gate.
    """
    total = values.size - LEAD_BYTES
    if total <= 0:
        raise ValueError("split is shorter than the required lead context")
    probabilities = {order: np.empty(total, dtype=np.float64) for order in ORDERS}
    signals = {
        name: np.empty(total, dtype=np.float64)
        for name in ("base_total", "base_distinct", "base_sparse_entropy", "full_entropy", "top_probability")
    }
    seen = {order: np.empty(total, dtype=bool) for order in ORDERS}
    seconds = {f"predict_n{order}": 0.0 for order in ORDERS}
    seconds.update(
        {
            "signal_dense": 0.0,
            "signal_full_entropy": 0.0,
            "signal_top_probability": 0.0,
            "signal_cheap_base": 0.0,
            "signal_seen_only": 0.0,
            "mix_2": 0.0,
            "mix_3": 0.0,
            "mix_5": 0.0,
            "mix_binned_3": 0.0,
        }
    )

    written = 0
    while written < total:
        count = min(EVAL_CHUNK_BYTES, total - written)
        low, high = written, written + count
        window = values[low : high + LEAD_BYTES]
        targets = values[low + LEAD_BYTES : high + LEAD_BYTES].astype(np.int64)

        contexts: dict[int, np.ndarray] = {}
        for order in ORDERS:
            clock = time.process_time()
            ids = context_ids_numpy(window, order, 256)[LEAD_BYTES - order :]
            probabilities[order][low:high] = models[order].probabilities(
                ids, targets, alpha=alphas[order]
            )
            seconds[f"predict_n{order}"] += time.process_time() - clock
            contexts[order] = ids

        # Free signal: was the higher-order context seen at all.
        clock = time.process_time()
        for order in ORDERS:
            seen[order][low:high] = models[order].context_signals(contexts[order])["seen"]
        seconds["signal_seen_only"] += time.process_time() - clock

        # Cheap base-model signals: count, distinct successors, sparse entropy.
        clock = time.process_time()
        cheap = models[BASE_ORDER].context_signals(contexts[BASE_ORDER])
        signals["base_total"][low:high] = cheap["total"]
        signals["base_distinct"][low:high] = cheap["distinct"]
        signals["base_sparse_entropy"][low:high] = cheap["sparse_entropy"]
        seconds["signal_cheap_base"] += time.process_time() - clock

        # Expensive signals: they need the dense 256-value distribution.
        clock = time.process_time()
        dense = models[BASE_ORDER].distributions(contexts[BASE_ORDER], alpha=alphas[BASE_ORDER])
        seconds["signal_dense"] += time.process_time() - clock
        clock = time.process_time()
        signals["full_entropy"][low:high] = hierarchy.byte_entropy_bits(dense)
        seconds["signal_full_entropy"] += time.process_time() - clock
        clock = time.process_time()
        signals["top_probability"][low:high] = hierarchy.top_probability(dense)
        seconds["signal_top_probability"] += time.process_time() - clock

        # Mixing cost, measured on real data with uniform weights.
        stacked = np.stack([probabilities[order][low:high] for order in ORDERS], axis=1)
        for components, label in ((2, "mix_2"), (3, "mix_3"), (5, "mix_5")):
            weights = np.full(components, 1.0 / components)
            clock = time.process_time()
            hierarchy.mixture_losses(stacked[:, :components], weights)
            seconds[label] += time.process_time() - clock
        table = np.full((4, 3), 1.0 / 3.0)
        bins = np.zeros(count, dtype=np.int64)
        clock = time.process_time()
        hierarchy.binned_mixture_losses(stacked[:, :3], bins, table)
        seconds["mix_binned_3"] += time.process_time() - clock

        del dense, stacked, contexts
        written = high

    losses = {order: -np.log2(probabilities[order]) for order in ORDERS}
    return PassArrays(
        evaluated_bytes=total,
        probabilities=probabilities,
        losses=losses,
        signals=signals,
        seen=seen,
        seconds=seconds,
    )


# -- gates ------------------------------------------------------------------


def gate_mask(
    pass_arrays: PassArrays, signal: str, threshold: float, direction: str, high_order: int
) -> np.ndarray:
    """Escalate to the higher-order model where the gate says so.

    The seen-check on the higher-order context is part of every gate. An
    unseen higher-order context has nothing to say, so escalating into it would
    only replace a real estimate with the back-off distribution; keeping the
    check is variable-order back-off, and it is free. Any further signal
    restricts escalation beyond that.
    """
    base = pass_arrays.seen[high_order]
    if signal == "seen_only":
        return base
    values = pass_arrays.signals[signal]
    if direction == "above":
        return base & (values > threshold)
    return base & (values < threshold)


def gate_frontier(
    signal: str,
    direction: str,
    high_order: int,
    validation: PassArrays,
    test: PassArrays,
) -> list[dict[str, object]]:
    points: list[dict[str, object]] = []
    quantiles = [0.0] if signal == "seen_only" else sorted(set(QUANTILE_GRID))
    for quantile in quantiles:
        if signal == "seen_only":
            threshold = float("nan")
        else:
            level = 1.0 - quantile if direction == "above" else quantile
            threshold = float(np.quantile(validation.signals[signal], level))
            if quantile == 0.0:
                threshold = math.inf if direction == "above" else -math.inf
            if quantile == 1.0:
                threshold = -math.inf if direction == "above" else math.inf
        validation_mask = gate_mask(validation, signal, threshold, direction, high_order)
        test_mask = gate_mask(test, signal, threshold, direction, high_order)
        validation_losses = np.where(
            validation_mask, validation.losses[high_order], validation.losses[BASE_ORDER]
        )
        test_losses = np.where(test_mask, test.losses[high_order], test.losses[BASE_ORDER])
        points.append(
            {
                "gate": f"N{BASE_ORDER}->N{high_order} {signal}",
                "signal": signal,
                "direction": direction,
                "high_order": high_order,
                "target_quantile": quantile,
                "threshold": threshold,
                "validation_bits_per_byte": float(validation_losses.mean()),
                "validation_escalated_fraction": float(validation_mask.mean()),
                "bits_per_byte": float(test_losses.mean()),
                "escalated_fraction": float(test_mask.mean()),
                "lookups_per_byte": hierarchy.mean_lookups_per_byte(test_mask),
                "name": f"N{BASE_ORDER}->N{high_order} {signal} {direction} q={quantile:g}",
            }
        )
    return points


def pick_validation_minimum(points: list[dict[str, object]]) -> dict[str, object]:
    return min(
        points,
        key=lambda point: (
            float(point["validation_bits_per_byte"]),
            float(point["validation_escalated_fraction"]),
        ),
    )


def pick_budget_rule(
    points: list[dict[str, object]], validation_base: float, validation_always: float
) -> dict[str, object] | None:
    gain = validation_base - validation_always
    if gain <= 0.0:
        return None
    eligible = [
        point
        for point in points
        if (validation_base - float(point["validation_bits_per_byte"])) >= GAIN_RETENTION_TARGET * gain
    ]
    if not eligible:
        return None
    return min(eligible, key=lambda point: float(point["validation_escalated_fraction"]))


# -- mixtures ---------------------------------------------------------------


def stack_for(pass_arrays: PassArrays, orders: tuple[int, ...]) -> np.ndarray:
    return np.stack([pass_arrays.probabilities[order] for order in orders], axis=1)


def seen_pattern_bins(pass_arrays: PassArrays, totals_edges: np.ndarray) -> np.ndarray:
    """Free seen-pattern crossed with quantile bins of the base context count.

    Four seen patterns (neither N=5 nor N=6, N=5 only, N=6 only, both) times
    ``TOTAL_QUANTILE_BINS`` count bins. Both parts are cheap signals.
    """
    pattern = pass_arrays.seen[5].astype(np.int64) + 2 * pass_arrays.seen[6].astype(np.int64)
    counts = np.searchsorted(totals_edges, pass_arrays.signals["base_total"])
    return pattern * TOTAL_QUANTILE_BINS + counts


# -- reporting --------------------------------------------------------------


def print_table(rows: list[dict[str, object]]) -> None:
    header = f"{'variant':<52}{'bits/byte':>11}{'val':>9}{'esc':>8}{'lookups':>9}{'s/MB':>8}"
    print(header)
    print("-" * len(header))
    for row in rows:
        validation = row.get("validation_bits_per_byte")
        cpu = row.get("cpu_seconds_per_mb")
        print(
            f"{str(row['name'])[:51]:<52}{float(row['bits_per_byte']):>11.4f}"
            f"{(float(validation) if validation is not None else float('nan')):>9.4f}"
            f"{float(row.get('escalated_fraction', 0.0)):>8.3f}"
            f"{float(row.get('lookups_per_byte', 1.0)):>9.2f}"
            f"{(float(cpu) if cpu is not None else float('nan')):>8.3f}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 2b: adaptive predictive model resolution")
    parser.add_argument("--corpus", type=Path, default=Path("data/enwik8"))
    parser.add_argument("--slice-bytes", type=int, default=DEFAULT_SLICE_BYTES)
    parser.add_argument("--slice-offset", type=int, default=DEFAULT_SLICE_OFFSET)
    parser.add_argument("--seed", type=int, default=20250921)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--fallback", choices=("uniform", "unigram"), default="unigram")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)

    data = read_slice(args.corpus, args.slice_offset, args.slice_bytes)
    split = build_split(args.slice_offset, args.slice_bytes)
    values = np.frombuffer(data, dtype=np.uint8)
    train = values[: split.train_end]
    validation_bytes = values[split.train_end : split.validation_end]
    test_bytes = values[split.validation_end :]

    rss = {"after_load": peak_rss_bytes()}

    models: dict[int, ConditionalCounts] = {}
    for order in ORDERS:
        models[order] = fit_byte_model(train, order, args.fallback)
        rss[f"after_fit_n{order}"] = peak_rss_bytes()

    alphas: dict[int, float] = {}
    alpha_scores: dict[str, dict[str, float]] = {}
    for order in ORDERS:
        contexts = context_ids_numpy(validation_bytes, order, 256)
        alphas[order], alpha_scores[str(order)] = select_alpha(
            models[order], contexts, validation_bytes[order:].astype(np.int64)
        )
        del contexts
    gc.collect()

    # Step 1 reproduction, on step 1's own evaluation set (not the aligned set).
    reproduction: dict[str, object] = {}
    for order in ORDERS:
        contexts = context_ids_numpy(test_bytes, order, 256)
        result = models[order].evaluate(
            contexts, test_bytes[order:].astype(np.int64), alpha=alphas[order]
        )
        reproduction[f"byte_order_{order}"] = {
            "bits_per_byte": result.cross_entropy_bits_per_symbol,
            "alpha": alphas[order],
            "unseen_context_fraction": result.unseen_context_fraction,
            "step1_expected": STEP1_EXPECTED.get(order),
        }
        del contexts
    gc.collect()
    for order, expected in STEP1_EXPECTED.items():
        got = float(reproduction[f"byte_order_{order}"]["bits_per_byte"])  # type: ignore[index]
        print(f"step 1 reproduction N={order}: {got:.4f} (expected {expected})")

    validation = run_pass(validation_bytes, models, alphas)
    rss["after_validation_pass"] = peak_rss_bytes()
    test = run_pass(test_bytes, models, alphas)
    rss["after_test_pass"] = peak_rss_bytes()

    megabytes = test.evaluated_bytes / 1e6
    seconds = {key: value / megabytes for key, value in test.seconds.items()}
    signal_cost = {
        "seen_only": seconds["signal_seen_only"] / len(ORDERS),
        "base_total": seconds["signal_cheap_base"],
        "base_distinct": seconds["signal_cheap_base"],
        "base_sparse_entropy": seconds["signal_cheap_base"],
        "full_entropy": seconds["signal_dense"] + seconds["signal_full_entropy"],
        "top_probability": seconds["signal_dense"] + seconds["signal_top_probability"],
    }

    validation_base = float(validation.losses[BASE_ORDER].mean())
    variants: list[dict[str, object]] = []

    # 1. Baselines: each order alone, on the aligned evaluation set.
    for order in ORDERS:
        variants.append(
            {
                "name": f"1. byte N={order} alone",
                "bits_per_byte": float(test.losses[order].mean()),
                "validation_bits_per_byte": float(validation.losses[order].mean()),
                "escalated_fraction": 0.0,
                "lookups_per_byte": 1.0,
                "cpu_seconds_per_mb": seconds[f"predict_n{order}"],
                "unseen_context_fraction": float((~test.seen[order]).mean()),
                "note": "unseen contexts fall back to the smoothed unigram",
            }
        )

    # 2. 'Always expensive' with variable-order back-off to N=4 (the sensible
    #    back-off: one free seen-check, then the base model).
    for order in (5, 6):
        mask = test.seen[order]
        validation_mask = validation.seen[order]
        variants.append(
            {
                "name": f"2. N={order} always, back-off to N=4 (variable-order back-off)",
                "bits_per_byte": float(
                    np.where(mask, test.losses[order], test.losses[BASE_ORDER]).mean()
                ),
                "validation_bits_per_byte": float(
                    np.where(
                        validation_mask, validation.losses[order], validation.losses[BASE_ORDER]
                    ).mean()
                ),
                "escalated_fraction": float(mask.mean()),
                "lookups_per_byte": 2.0,
                "cpu_seconds_per_mb": seconds["predict_n4"]
                + seconds[f"predict_n{order}"]
                + signal_cost["seen_only"],
                "note": "always consults the higher order; the base model covers unseen contexts",
            }
        )

    # 3. Gated escalation. Direction and threshold are both chosen on validation.
    gate_records: list[dict[str, object]] = []
    for high_order in (5, 6):
        validation_always = float(
            np.where(
                validation.seen[high_order],
                validation.losses[high_order],
                validation.losses[BASE_ORDER],
            ).mean()
        )
        for signal in GATE_SIGNALS:
            directions = ("above",) if signal == "seen_only" else ("above", "below")
            points: list[dict[str, object]] = []
            for direction in directions:
                points.extend(gate_frontier(signal, direction, high_order, validation, test))
            minimum = pick_validation_minimum(points)
            budget = pick_budget_rule(points, validation_base, validation_always)
            for rule, point in (("validation minimum", minimum), ("budget rule", budget)):
                if point is None:
                    continue
                cost = (
                    seconds["predict_n4"]
                    + signal_cost[signal]
                    + float(point["escalated_fraction"]) * seconds[f"predict_n{high_order}"]
                )
                record = {
                    **point,
                    "rule": rule,
                    "name": f"3. gate N4->N{high_order} {signal} ({rule})",
                    "cpu_seconds_per_mb": cost,
                    "signal_cpu_seconds_per_mb": signal_cost[signal],
                }
                gate_records.append(record)
                variants.append(record)
            gate_records.append({"frontier": points, "signal": signal, "high_order": high_order})

    # 4. Static mixtures, one global weight vector fitted by EM on validation.
    mixture_records: list[dict[str, object]] = []
    mixture_specs: tuple[tuple[str, tuple[int, ...]], ...] = (
        ("4. mixture N4/N5 (global weights)", (4, 5)),
        ("4. mixture N4/N6 (global weights)", (4, 6)),
        ("4. mixture N4/N5/N6 (global weights)", (4, 5, 6)),
        ("6. mixture N2..N6 (context mixing reference)", (2, 3, 4, 5, 6)),
    )
    for name, orders in mixture_specs:
        validation_stack = stack_for(validation, orders)
        weights = hierarchy.fit_mixture_weights(validation_stack)
        test_stack = stack_for(test, orders)
        mix_key = {2: "mix_2", 3: "mix_3", 5: "mix_5"}.get(len(orders), "mix_3")
        cost = sum(seconds[f"predict_n{order}"] for order in orders) + seconds[mix_key]
        record = {
            "name": name,
            "orders": list(orders),
            "weights": [float(value) for value in weights],
            "weights_fitted_on": "validation split only, EM with uniform initialisation",
            "bits_per_byte": float(hierarchy.mixture_losses(test_stack, weights).mean()),
            "validation_bits_per_byte": float(
                hierarchy.mixture_losses(validation_stack, weights).mean()
            ),
            "escalated_fraction": 1.0,
            "lookups_per_byte": float(len(orders)),
            "cpu_seconds_per_mb": cost,
        }
        mixture_records.append(record)
        variants.append(record)
        del validation_stack, test_stack

    # 5. Context-dependent mixture weights: the weight of each component
    #    depends on a cheap context signal, fitted as a small lookup table.
    totals_edges = np.quantile(
        validation.signals["base_total"],
        np.linspace(0.0, 1.0, TOTAL_QUANTILE_BINS + 1)[1:-1],
    )
    totals_edges = np.unique(totals_edges)
    entropy_edges = np.unique(
        np.quantile(
            validation.signals["base_sparse_entropy"],
            np.linspace(0.0, 1.0, ENTROPY_QUANTILE_BINS + 1)[1:-1],
        )
    )
    orders = (4, 5, 6)
    validation_stack = stack_for(validation, orders)
    test_stack = stack_for(test, orders)
    context_specs = (
        (
            "5. mixture N4/N5/N6, weights by seen-pattern x count bin",
            4 * TOTAL_QUANTILE_BINS,
            seen_pattern_bins(validation, totals_edges),
            seen_pattern_bins(test, totals_edges),
            signal_cost["seen_only"] + signal_cost["base_total"],
        ),
        (
            "5. mixture N4/N5/N6, weights by sparse-entropy bin",
            int(entropy_edges.size) + 1,
            np.searchsorted(entropy_edges, validation.signals["base_sparse_entropy"]),
            np.searchsorted(entropy_edges, test.signals["base_sparse_entropy"]),
            signal_cost["base_sparse_entropy"],
        ),
    )
    context_records: list[dict[str, object]] = []
    for name, bins, validation_bins, test_bins, extra_cost in context_specs:
        table = hierarchy.fit_binned_mixture_weights(
            validation_stack, validation_bins, bins, min_count=MIN_BIN_COUNT
        )
        record = {
            "name": name,
            "orders": list(orders),
            "bins": bins,
            "min_bin_count": MIN_BIN_COUNT,
            "populated_bins": int(np.bincount(validation_bins, minlength=bins).astype(bool).sum()),
            "bin_counts": np.bincount(validation_bins, minlength=bins).tolist(),
            "weight_table": table.tolist(),
            "weights_fitted_on": "validation split only, EM per bin, global fallback below min_count",
            "bits_per_byte": float(
                hierarchy.binned_mixture_losses(test_stack, test_bins, table).mean()
            ),
            "validation_bits_per_byte": float(
                hierarchy.binned_mixture_losses(validation_stack, validation_bins, table).mean()
            ),
            "escalated_fraction": 1.0,
            "lookups_per_byte": float(len(orders)),
            "cpu_seconds_per_mb": sum(seconds[f"predict_n{order}"] for order in orders)
            + seconds["mix_binned_3"]
            + extra_cost,
        }
        context_records.append(record)
        variants.append(record)

    for row in variants:
        base_bits = float(
            [item for item in variants if item["name"] == f"1. byte N={BASE_ORDER} alone"][0][
                "bits_per_byte"
            ]
        )
        row["gain_over_n4_bits_per_byte"] = base_bits - float(row["bits_per_byte"])
        base_cost = seconds[f"predict_n{BASE_ORDER}"]
        extra = float(row["cpu_seconds_per_mb"]) - base_cost
        row["extra_cpu_seconds_per_mb"] = extra
        row["gain_per_extra_cpu_second_bits_per_byte"] = (
            row["gain_over_n4_bits_per_byte"] / extra if extra > 1e-12 else None
        )
        row["validation_test_gap_bits_per_byte"] = (
            float(row["bits_per_byte"]) - float(row["validation_bits_per_byte"])
            if row.get("validation_bits_per_byte") is not None
            else None
        )

    rss["final"] = peak_rss_bytes()
    payload = {
        "experiment": "model_resolution_benchmark",
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": args.corpus.name,
            "path": str(args.corpus),
            "sha256": sha256_file(args.corpus),
            "file_bytes": args.corpus.stat().st_size,
        },
        "split": split.as_dict(),
        "seed": args.seed,
        "fallback": args.fallback,
        "orders": list(ORDERS),
        "base_order": BASE_ORDER,
        "alignment": {
            "lead_bytes": LEAD_BYTES,
            "note": "every evaluated byte has a full 6-byte context, so all orders see the same bytes",
            "evaluated_test_bytes": test.evaluated_bytes,
            "evaluated_validation_bytes": validation.evaluated_bytes,
        },
        "runtime": runtime_info().as_dict(),
        "alpha_grid": list(ALPHA_GRID),
        "alpha_selected_on": "validation split only",
        "alphas": {str(order): alphas[order] for order in ORDERS},
        "alpha_scores": alpha_scores,
        "step1_reproduction": reproduction,
        "selection_rules": {
            "validation minimum": "the threshold and direction minimising validation bits/byte",
            "budget rule": (
                "the smallest validation escalation rate keeping "
                f"{GAIN_RETENTION_TARGET:.0%} of the gain that always-escalate buys over N=4"
            ),
            "note": "nothing is selected on the test split",
        },
        "variants": variants,
        "gate_frontiers": [item for item in gate_records if "frontier" in item],
        "mixtures": mixture_records,
        "context_dependent_mixtures": context_records,
        "context_bin_edges": {
            "base_total": totals_edges.tolist(),
            "base_sparse_entropy": entropy_edges.tolist(),
        },
        "timing_seconds_per_mb": seconds,
        "gate_signal_cost_seconds_per_mb": signal_cost,
        "timing_note": (
            "CPU time (process_time) over the vectorised chunked test pass, divided by the "
            "evaluated megabytes. predict_nK is the context id computation plus the sparse "
            "lookup for order K. signal_dense is the dense 256-value distribution, which "
            "full_entropy and top_probability both need. signal_cheap_base returns count, "
            "distinct successors and sparse entropy together, so the three share one figure. "
            "signal_seen_only is divided by the number of orders, since the loop timed all five."
        ),
        "model_size_bytes": {
            str(order): models[order].size_bytes() for order in ORDERS
        },
        "sparse_entropy_table_bytes": {
            str(order): models[order].sparse_entropy_table_bytes() for order in ORDERS
        },
        "stored_contexts": {str(order): models[order].stored_contexts for order in ORDERS},
        "peak_rss_bytes": rss,
        "peak_rss_note": "ru_maxrss is a monotonic high-water mark for the whole process",
    }

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = args.out / f"model_resolution_benchmark-{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print_table(variants)
    print("\ngate signal cost (CPU s/MB):")
    for name, value in signal_cost.items():
        print(f"  {name:<24}{value:.4f}")
    print(f"\npeak RSS: {rss['final'] / 1e9:.3f} GB")
    print(f"raw results: {out_path}")


if __name__ == "__main__":
    main()
