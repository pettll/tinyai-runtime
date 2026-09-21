"""EXPERIMENTAL research driver (disposable code, see experiments/README.md).

Question (decision gate for step 2): can a predictor run a cheap byte-level
model first and invoke a bit-level model only when byte-level uncertainty
warrants the extra sequential work?

Setup is exactly step 1's: enwik8 bytes 1,000,000 to 9,000,000, contiguous
80/10/10 split, smoothing alpha, mixing weight and every gate threshold chosen
on the validation split only, all reported numbers on test only.

Cheap model:     byte order-4 count model          1 sequential step per byte
Expensive model: bit order-16 count model with the
                 bit position inside the byte      8 sequential steps per byte

The refined distribution is defined in ``tinyai.hierarchy``: per bit, a linear
interpolation of the byte model's marginalised bit conditional and the bit
model's conditional. It is a proper distribution over the 256 byte values for
every mixing weight, which ``tests/test_hierarchy.py`` checks by enumeration.

Memory: step 1's driver peaked at 2.33 GB, almost all of it temporary int64
context arrays for the 51,200,000-bit training stream. Here the bit model is
counted in chunks with int32 context ids and a dense bincount accumulator, and
the held-out pass is chunked too, so nothing proportional to the whole bit
stream is ever materialised in int64.

Usage: python experiments/hierarchical_benchmark.py [--corpus data/enwik8] ...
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

BYTE_ORDER = 4
CHEAP_ABLATION_ORDER = 3
BIT_ORDER = 16
BITS = hierarchy.BITS_PER_BYTE
# Bytes of left context every evaluated byte needs: 4 for the byte model and 2
# for the 16-bit context, so the aligned evaluation starts at byte 4.
LEAD_BYTES = max(BYTE_ORDER, BIT_ORDER // BITS)

WEIGHT_GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)
QUANTILE_GRID = tuple(round(value, 4) for value in np.linspace(0.0, 1.0, 15))
BENEFIT_BINS = 24
PRICE_GRID = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05)
# Validation rule for the single reported operating point of each gate: the
# smallest refined fraction that keeps at least this share of the gain that
# always-refine buys over the byte model alone.
GAIN_RETENTION_TARGET = 0.90
SINGLE_CALL_SAMPLES = 300
FIT_CHUNK_BYTES = 500_000
EVAL_CHUNK_BYTES = 16_384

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
    byte_losses: np.ndarray
    entropy: np.ndarray
    top_probability: np.ndarray
    refined_losses: dict[float, np.ndarray]
    ablation_losses: dict[float, np.ndarray]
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

def positional_bit_keys(byte_chunk: np.ndarray, *, skip: int) -> np.ndarray:
    """``context * 2 + bit`` keys for the positional bit model, as int32.

    ``byte_chunk`` starts on a byte boundary and its first ``skip`` bits are
    context only. Max key is ``((2 ** 16 - 1) * 8 + 7) * 2 + 1 = 1,048,575``,
    so int32 is ample and a dense bincount is affordable.
    """
    bits = np.unpackbits(byte_chunk).astype(np.int32)
    length = bits.size - skip
    if length <= 0:
        raise ValueError("chunk is shorter than the bit context")
    identifiers = np.zeros(length, dtype=np.int32)
    for offset in range(BIT_ORDER):
        identifiers *= 2
        identifiers += bits[skip - BIT_ORDER + offset : skip - BIT_ORDER + offset + length]
    positions = (np.arange(skip, bits.size, dtype=np.int32) % BITS)
    identifiers *= BITS
    identifiers += positions
    identifiers *= 2
    identifiers += bits[skip:]
    return identifiers

def fit_bit_model(train: np.ndarray, fallback: str) -> ConditionalCounts:
    """Chunked counting of the positional bit model, never materialising int64."""
    table_size = ((1 << BIT_ORDER) * BITS) * 2
    accumulator = np.zeros(table_size, dtype=np.int64)
    lead = BIT_ORDER // BITS
    start = 0
    while start < train.size:
        stop = min(start + FIT_CHUNK_BYTES, train.size)
        chunk_start = max(0, start - lead)
        skip = BIT_ORDER if start > 0 else BIT_ORDER
        chunk = train[chunk_start:stop]
        if start == 0:
            keys = positional_bit_keys(chunk, skip=BIT_ORDER)
        else:
            keys = positional_bit_keys(chunk, skip=skip)
        accumulator += np.bincount(keys, minlength=table_size)
        del keys
        start = stop
    present = np.flatnonzero(accumulator)
    model = ConditionalCounts.from_sparse_counts(
        alphabet_size=2,
        keys=present,
        counts=accumulator[present],
        fallback=fallback,
    )
    del accumulator, present
    gc.collect()
    return model

def bit_contexts_for(byte_chunk: np.ndarray, *, skip: int) -> tuple[np.ndarray, np.ndarray]:
    """Positional bit context ids and the observed bits, for evaluation."""
    keys = positional_bit_keys(byte_chunk, skip=skip)
    return keys >> 1, (keys & 1)

def select_alpha(model: ConditionalCounts, contexts: np.ndarray, symbols: np.ndarray) -> tuple[float, dict[str, float]]:
    scores = {
        str(alpha): model.evaluate(contexts, symbols, alpha=alpha).cross_entropy_bits_per_symbol
        for alpha in ALPHA_GRID
    }
    best = min(ALPHA_GRID, key=lambda alpha: (scores[str(alpha)], alpha))
    return best, scores

# -- the heavy held-out pass ------------------------------------------------

def run_pass(
    values: np.ndarray,
    *,
    byte_model: ConditionalCounts,
    byte_alpha: float,
    bit_model: ConditionalCounts,
    bit_alpha: float,
    ablation_model: ConditionalCounts | None,
    ablation_alpha: float,
) -> PassArrays:
    """Chunked evaluation of one split. Returns per-byte arrays, not aggregates."""
    total = values.size - LEAD_BYTES
    if total <= 0:
        raise ValueError("split is shorter than the required lead context")
    byte_losses = np.empty(total, dtype=np.float64)
    entropy = np.empty(total, dtype=np.float64)
    top = np.empty(total, dtype=np.float64)
    refined = {weight: np.empty(total, dtype=np.float64) for weight in WEIGHT_GRID}
    ablation = {weight: np.empty(total, dtype=np.float64) for weight in WEIGHT_GRID} if ablation_model else {}
    seconds = {"byte": 0.0, "gate": 0.0, "refine": 0.0, "ablation": 0.0}
    timing_weight = WEIGHT_GRID[1]

    written = 0
    while written < total:
        count = min(EVAL_CHUNK_BYTES, total - written)
        low = written
        high = written + count
        window = values[low : high + LEAD_BYTES]
        targets = values[low + LEAD_BYTES : high + LEAD_BYTES].astype(np.int64)
        rows = np.arange(count)

        clock = time.process_time()
        byte_contexts = context_ids_numpy(window, BYTE_ORDER, 256)[LEAD_BYTES - BYTE_ORDER :]
        dense = byte_model.distributions(byte_contexts, alpha=byte_alpha)
        byte_losses[low:high] = -np.log2(dense[rows, targets])
        seconds["byte"] += time.process_time() - clock

        clock = time.process_time()
        entropy[low:high] = hierarchy.byte_entropy_bits(dense)
        top[low:high] = hierarchy.top_probability(dense)
        seconds["gate"] += time.process_time() - clock

        clock = time.process_time()
        byte_bits = hierarchy.byte_derived_bit_probabilities(dense, targets)
        bit_contexts, observed = bit_contexts_for(window, skip=LEAD_BYTES * BITS)
        model_bits = bit_model.probabilities(bit_contexts, observed, alpha=bit_alpha).reshape(count, BITS)
        refined[timing_weight][low:high] = hierarchy.losses_from_bit_probabilities(
            hierarchy.mix_bit_probabilities(byte_bits, model_bits, timing_weight)
        )
        seconds["refine"] += time.process_time() - clock

        for weight in WEIGHT_GRID:
            if weight == timing_weight:
                continue
            refined[weight][low:high] = hierarchy.losses_from_bit_probabilities(
                hierarchy.mix_bit_probabilities(byte_bits, model_bits, weight)
            )

        if ablation_model is not None:
            clock = time.process_time()
            cheap_contexts = context_ids_numpy(window, CHEAP_ABLATION_ORDER, 256)[
                LEAD_BYTES - CHEAP_ABLATION_ORDER :
            ]
            cheap_dense = ablation_model.distributions(cheap_contexts, alpha=ablation_alpha)
            cheap_bits = hierarchy.byte_derived_bit_probabilities(cheap_dense, targets)
            ablation[timing_weight][low:high] = hierarchy.losses_from_bit_probabilities(
                hierarchy.mix_bit_probabilities(byte_bits, cheap_bits, timing_weight)
            )
            seconds["ablation"] += time.process_time() - clock
            for weight in WEIGHT_GRID:
                if weight == timing_weight:
                    continue
                ablation[weight][low:high] = hierarchy.losses_from_bit_probabilities(
                    hierarchy.mix_bit_probabilities(byte_bits, cheap_bits, weight)
                )
            del cheap_contexts, cheap_dense, cheap_bits

        del dense, byte_bits, model_bits, bit_contexts, observed, byte_contexts
        written = high

    return PassArrays(
        evaluated_bytes=total,
        byte_losses=byte_losses,
        entropy=entropy,
        top_probability=top,
        refined_losses=refined,
        ablation_losses=ablation,
        seconds=seconds,
    )

# -- variants ---------------------------------------------------------------

def frontier_for_gate(
    name: str,
    signal_validation: np.ndarray,
    signal_test: np.ndarray,
    refine_when: str,
    validation: PassArrays,
    test: PassArrays,
    weight: float,
) -> list[dict[str, object]]:
    """Threshold sweep. Every threshold is a quantile of the validation signal."""
    points: list[dict[str, object]] = []
    quantiles = sorted(set(QUANTILE_GRID))
    for quantile in quantiles:
        level = 1.0 - quantile if refine_when == "above" else quantile
        threshold = float(np.quantile(signal_validation, level))
        if quantile == 0.0:
            threshold = math.inf if refine_when == "above" else -math.inf
        if quantile == 1.0:
            threshold = -math.inf if refine_when == "above" else math.inf
        validation_mask = hierarchy.refine_mask(signal_validation, threshold, refine_when=refine_when)
        test_mask = hierarchy.refine_mask(signal_test, threshold, refine_when=refine_when)
        validation_summary = hierarchy.summarise(
            name,
            hierarchy.gated_losses(validation.byte_losses, validation.refined_losses[weight], validation_mask),
            validation_mask,
        )
        test_summary = hierarchy.summarise(
            name,
            hierarchy.gated_losses(test.byte_losses, test.refined_losses[weight], test_mask),
            test_mask,
        )
        points.append(
            {
                "gate": name,
                "target_refined_fraction": quantile,
                "name": f"{name} q={quantile:g}",
                "threshold": threshold,
                "validation_bits_per_byte": validation_summary.bits_per_byte,
                "validation_refined_fraction": validation_summary.refined_fraction,
                **test_summary.as_dict(),
                "name": f"{name} q={quantile:g}",
            }
        )
    return points

def pick_operating_point(
    points: list[dict[str, object]], validation_byte: float, validation_always: float
) -> dict[str, object] | None:
    """Smallest refined fraction on validation that keeps the gain target."""
    gain = validation_byte - validation_always
    if gain <= 0.0:
        return None
    eligible = [
        point
        for point in points
        if (validation_byte - float(point["validation_bits_per_byte"])) >= GAIN_RETENTION_TARGET * gain
    ]
    if not eligible:
        return None
    return min(eligible, key=lambda point: float(point["validation_refined_fraction"]))

def benefit_frontier(
    validation: PassArrays, test: PassArrays, weight: float
) -> tuple[list[dict[str, object]], list[float], list[float]]:
    edges = hierarchy.quantile_bin_edges(validation.entropy, BENEFIT_BINS)
    benefits = hierarchy.mean_benefit_per_bin(
        validation.entropy, edges, validation.byte_losses, validation.refined_losses[weight]
    )
    points: list[dict[str, object]] = []
    for price in PRICE_GRID:
        mask = hierarchy.benefit_gate_mask(test.entropy, edges, benefits, price)
        summary = hierarchy.summarise(
            "benefit",
            hierarchy.gated_losses(test.byte_losses, test.refined_losses[weight], mask),
            mask,
        )
        points.append(
            {
                "gate": "benefit",
                "price_per_step_bits": price,
                **summary.as_dict(),
                "name": f"benefit price={price:g}",
            }
        )
    return points, edges.tolist(), benefits.tolist()

# -- single-call path -------------------------------------------------------

def single_call_latency(
    values: np.ndarray,
    byte_model: ConditionalCounts,
    byte_alpha: float,
    bit_model: ConditionalCounts,
    bit_alpha: float,
    weight: float,
    rng: random.Random,
) -> dict[str, float]:
    """Cold and warm per-byte latency through the pure-Python lookup path."""
    positions = [rng.randrange(LEAD_BYTES, values.size) for _ in range(SINGLE_CALL_SAMPLES + 1)]

    def byte_context(position: int) -> int:
        identifier = 0
        for symbol in values[position - BYTE_ORDER : position]:
            identifier = identifier * 256 + int(symbol)
        return identifier

    def byte_only(position: int) -> float:
        dense = byte_model.distribution(byte_context(position), alpha=byte_alpha)
        top = max(dense)
        entropy = -sum(value * math.log2(value) for value in dense if value > 0.0)
        return top + entropy

    def refined(position: int) -> float:
        dense = byte_model.distribution(byte_context(position), alpha=byte_alpha)
        top = max(dense)
        entropy = -sum(value * math.log2(value) for value in dense if value > 0.0)
        history = int.from_bytes(bytes(values[position - 2 : position].tolist()), "big")
        target = int(values[position])
        total = 0.0
        low, size = 0, 256
        for index in range(BITS):
            bit = (target >> (BITS - 1 - index)) & 1
            half = size // 2
            upper = sum(dense[low + half : low + size])
            whole = sum(dense[low : low + size])
            byte_one = upper / whole if whole > 0.0 else 0.5
            context = ((history & 0xFFFF) * BITS) + index
            model_one = bit_model.distribution(context, alpha=bit_alpha)[1]
            one = (1.0 - weight) * byte_one + weight * model_one
            probability = one if bit else 1.0 - one
            total -= math.log2(probability)
            history = (history << 1) | bit
            if bit:
                low += half
            size = half
        return total + top + entropy

    results: dict[str, float] = {}
    for label, function in (("byte_only", byte_only), ("refined", refined)):
        start = time.perf_counter()
        function(positions[0])
        results[f"cold_{label}_seconds_per_byte"] = time.perf_counter() - start
        start = time.perf_counter()
        for position in positions[1:]:
            function(position)
        results[f"warm_{label}_seconds_per_byte"] = (
            time.perf_counter() - start
        ) / SINGLE_CALL_SAMPLES
    return results

# -- reporting --------------------------------------------------------------

def print_table(rows: list[dict[str, object]]) -> None:
    header = (
        f"{'variant':<34}{'bits/byte':>11}{'bits/bit':>10}{'refined':>10}{'steps/B':>9}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{str(row['name']):<34}{float(row['bits_per_byte']):>11.4f}"
            f"{float(row['bits_per_bit']):>10.4f}"
            f"{float(row['refined_fraction']):>10.4f}{float(row['mean_steps_per_byte']):>9.3f}"
        )

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 2: adaptive predictive resolution")
    parser.add_argument("--corpus", type=Path, default=Path("data/enwik8"))
    parser.add_argument("--slice-bytes", type=int, default=DEFAULT_SLICE_BYTES)
    parser.add_argument("--slice-offset", type=int, default=DEFAULT_SLICE_OFFSET)
    parser.add_argument("--seed", type=int, default=20250921)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--fallback", choices=("uniform", "unigram"), default="unigram")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--skip-single-call", action="store_true")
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

    byte_model = fit_byte_model(train, BYTE_ORDER, args.fallback)
    rss["after_byte_fit"] = peak_rss_bytes()
    bit_model = fit_bit_model(train, args.fallback)
    rss["after_bit_fit"] = peak_rss_bytes()
    ablation_model = None if args.skip_ablation else fit_byte_model(train, CHEAP_ABLATION_ORDER, args.fallback)

    # Alpha on validation only, exactly as in step 1.
    byte_validation_contexts = context_ids_numpy(validation_bytes, BYTE_ORDER, 256)
    byte_alpha, byte_alpha_scores = select_alpha(
        byte_model, byte_validation_contexts, validation_bytes[BYTE_ORDER:].astype(np.int64)
    )
    del byte_validation_contexts
    bit_contexts, bit_symbols = bit_contexts_for(validation_bytes, skip=BIT_ORDER)
    bit_alpha, bit_alpha_scores = select_alpha(bit_model, bit_contexts, bit_symbols)
    del bit_contexts, bit_symbols
    ablation_alpha, ablation_alpha_scores = 0.0, {}
    if ablation_model is not None:
        contexts = context_ids_numpy(validation_bytes, CHEAP_ABLATION_ORDER, 256)
        ablation_alpha, ablation_alpha_scores = select_alpha(
            ablation_model, contexts, validation_bytes[CHEAP_ABLATION_ORDER:].astype(np.int64)
        )
        del contexts
    gc.collect()

    # Step 1 reproduction on the step 1 evaluation sets (not the aligned set).
    step1_byte = byte_model.evaluate(
        context_ids_numpy(test_bytes, BYTE_ORDER, 256),
        test_bytes[BYTE_ORDER:].astype(np.int64),
        alpha=byte_alpha,
    )
    step1_bit_contexts, step1_bit_symbols = bit_contexts_for(test_bytes, skip=BIT_ORDER)
    step1_bit = bit_model.evaluate(step1_bit_contexts, step1_bit_symbols, alpha=bit_alpha)
    del step1_bit_contexts, step1_bit_symbols
    gc.collect()
    reproduction = {
        "byte_order_4_bits_per_byte": step1_byte.cross_entropy_bits_per_symbol,
        "byte_order_4_alpha": byte_alpha,
        "byte_order_4_expected": 2.5282,
        "bit_pos_order_16_bits_per_byte": step1_bit.cross_entropy_bits_per_symbol * BITS,
        "bit_pos_order_16_alpha": bit_alpha,
        "bit_pos_order_16_expected": 3.3397,
    }
    print(
        f"step 1 reproduction: byte N=4 {reproduction['byte_order_4_bits_per_byte']:.4f} "
        f"(expected 2.5282), bit+pos N=16 {reproduction['bit_pos_order_16_bits_per_byte']:.4f} "
        f"(expected 3.3397)"
    )

    common = dict(
        byte_model=byte_model,
        byte_alpha=byte_alpha,
        bit_model=bit_model,
        bit_alpha=bit_alpha,
        ablation_model=ablation_model,
        ablation_alpha=ablation_alpha,
    )
    validation = run_pass(validation_bytes, **common)
    rss["after_validation_pass"] = peak_rss_bytes()
    test = run_pass(test_bytes, **common)
    rss["after_test_pass"] = peak_rss_bytes()

    # Mixing weight on validation only.
    validation_always = {
        weight: float(validation.refined_losses[weight].mean()) for weight in WEIGHT_GRID
    }
    weight = min(WEIGHT_GRID, key=lambda value: (validation_always[value], value))
    validation_byte_only = float(validation.byte_losses.mean())

    none_mask = np.zeros(test.evaluated_bytes, dtype=bool)
    every_mask = np.ones(test.evaluated_bytes, dtype=bool)
    variants: list[dict[str, object]] = [
        hierarchy.summarise("1. byte N=4 alone", test.byte_losses, none_mask).as_dict(),
        {
            **hierarchy.summarise(
                "2. bit+pos N=16 alone", test.refined_losses[1.0], every_mask
            ).as_dict(),
            "mean_steps_per_byte": float(BITS),
            "note": "no byte model is consulted, so the cost is 8 steps, not 1 + 8",
        },
        hierarchy.summarise(
            f"3. always refine (w={weight})", test.refined_losses[weight], every_mask
        ).as_dict(),
    ]

    entropy_points = frontier_for_gate(
        "entropy", validation.entropy, test.entropy, "above", validation, test, weight
    )
    confidence_points = frontier_for_gate(
        "top_probability",
        validation.top_probability,
        test.top_probability,
        "below",
        validation,
        test,
        weight,
    )
    benefit_points, benefit_edges, benefit_values = benefit_frontier(validation, test, weight)

    chosen_entropy = pick_operating_point(
        entropy_points, validation_byte_only, validation_always[weight]
    )
    chosen_confidence = pick_operating_point(
        confidence_points, validation_byte_only, validation_always[weight]
    )
    for label, point in (("4. entropy gate", chosen_entropy), ("5. confidence gate", chosen_confidence)):
        if point is not None:
            variants.append({**point, "name": f"{label} (budget rule: smallest refine rate keeping {GAIN_RETENTION_TARGET:.0%} of the validation gain)"})

    oracle = hierarchy.oracle_mask(test.byte_losses, test.refined_losses[weight])
    oracle_summary = hierarchy.summarise(
        "7. oracle gate", hierarchy.gated_losses(test.byte_losses, test.refined_losses[weight], oracle), oracle
    )
    flag_bits = hierarchy.flag_entropy_bits(oracle)
    variants.append(oracle_summary.as_dict())
    variants.append(
        {
            **oracle_summary.as_dict(),
            "name": "7b. oracle + flag cost",
            "bits_per_byte": oracle_summary.bits_per_byte + flag_bits,
            "bits_per_bit": (oracle_summary.bits_per_byte + flag_bits) / BITS,
        }
    )

    ablation: dict[str, object] = {}
    if ablation_model is not None:
        validation_ablation = {
            value: float(validation.ablation_losses[value].mean()) for value in WEIGHT_GRID
        }
        ablation_weight = min(WEIGHT_GRID, key=lambda value: (validation_ablation[value], value))
        ablation_summary = hierarchy.summarise(
            f"8. ablation byte N=4 + byte N=3 (w={ablation_weight})",
            test.ablation_losses[ablation_weight],
            none_mask,
        )
        ablation = {
            "weight": ablation_weight,
            "validation_bits_per_byte": validation_ablation,
            "alpha": ablation_alpha,
            "alpha_scores": ablation_alpha_scores,
            "test": ablation_summary.as_dict(),
            "note": "mixes two byte models with the same per-bit rule; costs 1 extra step, not 8",
        }
        variants.append(ablation_summary.as_dict())

    test_megabytes = test.evaluated_bytes / 1e6
    timing = {
        "note": (
            "CPU time (process_time) for the vectorised chunked path on the test split. "
            "byte covers the dense 256-value distribution and the byte loss; gate covers "
            "entropy and top probability; refine covers deriving the bit conditionals from "
            "the byte distribution, the bit-model lookups and one mixing pass. A gated "
            "variant costs byte + gate + refined_fraction * refine."
        ),
        "byte_seconds_per_mb": test.seconds["byte"] / test_megabytes,
        "gate_seconds_per_mb": test.seconds["gate"] / test_megabytes,
        "refine_seconds_per_mb": test.seconds["refine"] / test_megabytes,
        "ablation_seconds_per_mb": test.seconds["ablation"] / test_megabytes,
    }
    for row in variants:
        if str(row["name"]).startswith("2."):
            # The bit-only path shares no work with the cascade and its cost was
            # not isolated in this driver, so no composed figure is reported.
            row["cpu_seconds_per_mb"] = None
            continue
        fraction = float(row["refined_fraction"])
        row["cpu_seconds_per_mb"] = (
            timing["byte_seconds_per_mb"]
            + timing["gate_seconds_per_mb"]
            + fraction * timing["refine_seconds_per_mb"]
        )

    single_call: dict[str, float] = {}
    if not args.skip_single_call:
        single_call = single_call_latency(
            test_bytes, byte_model, byte_alpha, bit_model, bit_alpha, weight, random.Random(args.seed)
        )

    rss["final"] = peak_rss_bytes()
    payload = {
        "experiment": "hierarchical_benchmark",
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
        "alignment": {
            "lead_bytes": LEAD_BYTES,
            "note": "every evaluated byte has both a full 4-byte and a full 16-bit context",
            "evaluated_test_bytes": test.evaluated_bytes,
            "evaluated_validation_bytes": validation.evaluated_bytes,
        },
        "runtime": runtime_info().as_dict(),
        "alpha_grid": list(ALPHA_GRID),
        "alpha_selected_on": "validation split only",
        "byte_alpha": byte_alpha,
        "byte_alpha_scores": byte_alpha_scores,
        "bit_alpha": bit_alpha,
        "bit_alpha_scores": bit_alpha_scores,
        "weight_grid": list(WEIGHT_GRID),
        "weight_selected_on": "validation split only",
        "selected_weight": weight,
        "validation_always_refine_bits_per_byte": validation_always,
        "validation_byte_only_bits_per_byte": validation_byte_only,
        "step1_reproduction": reproduction,
        "variants": variants,
        "entropy_frontier": entropy_points,
        "confidence_frontier": confidence_points,
        "benefit_frontier": benefit_points,
        "benefit_bin_edges": benefit_edges,
        "benefit_mean_gain_bits": benefit_values,
        "oracle_flag_entropy_bits_per_byte": flag_bits,
        "ablation": ablation,
        "timing": timing,
        "single_call_latency": single_call,
        "model_size_bytes": {
            "byte_order_4": byte_model.size_bytes(),
            "bit_pos_order_16": bit_model.size_bytes(),
            "byte_order_3_ablation": ablation_model.size_bytes() if ablation_model else None,
            "cascade_total": byte_model.size_bytes() + bit_model.size_bytes(),
        },
        "stored_contexts": {
            "byte_order_4": byte_model.stored_contexts,
            "bit_pos_order_16": bit_model.stored_contexts,
        },
        "peak_rss_bytes": rss,
        "peak_rss_note": "ru_maxrss is a monotonic high-water mark for the whole process",
    }

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = args.out / f"hierarchical_benchmark-{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nmixing weight chosen on validation: w = {weight}")
    print_table(variants)
    print("\nentropy gate frontier (test):")
    print_table(entropy_points)
    print("\nconfidence gate frontier (test):")
    print_table(confidence_points)
    print("\nbenefit gate frontier (test):")
    print_table(benefit_points)
    print(f"\noracle refine/not-refine flag cost: {flag_bits:.4f} bits/byte")
    print(
        f"cpu seconds per MB: byte {timing['byte_seconds_per_mb']:.3f}, "
        f"gate {timing['gate_seconds_per_mb']:.3f}, refine {timing['refine_seconds_per_mb']:.3f}"
    )
    print(f"peak RSS: {rss['final'] / 1e9:.3f} GB")
    print(f"raw results: {out_path}")

if __name__ == "__main__":
    main()
