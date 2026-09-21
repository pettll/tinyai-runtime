"""EXPERIMENTAL research driver (disposable code, see experiments/README.md).

Question (decision gate for step 1): how much exploitable statistical structure
does bit-level context give compared with byte-level context, on held-out data,
and at what cost in sequential prediction steps, latency and memory?

Unit of prediction: one bit (alphabet 2, MSB first, matching
``tinyai.BitRepresentation``) or one byte (alphabet 256). Every cross entropy is
reported in both bits per bit and bits per byte, because the two units differ by
a factor of eight for the same information.

Hypothesis under test: an order-N bit model with N < 8 cannot see a whole
previous byte, so it should lose to a byte model that can; conditioning the bit
model on the position within the byte should recover part of that gap.

Models: count-based N-gram (``tinyai.ngram``) with additive smoothing, alpha
selected on a validation split only. Baselines: random, frequency (N = 0), and
zlib/lzma on the test slice as a reference point (not a like-for-like model).

Usage: python experiments/ngram_benchmark.py [--corpus data/enwik8] ...
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import argparse
import gc
import hashlib
import json
import lzma
import random
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tinyai import BitRepresentation  # noqa: E402
from tinyai.metrics import Timer, peak_rss_bytes, runtime_info  # noqa: E402
from tinyai.ngram import ConditionalCounts, context_ids_numpy  # noqa: E402

# A slice of 8,000,000 bytes is large enough for order-3 and order-4 byte
# contexts to be populated and small enough to fit comfortably in memory on a
# 12 GB machine. The default offset of 1,000,000 bytes skips the XML header and
# the first megabyte of the dump, which begin with the <mediawiki> preamble and
# siteinfo block and are not representative of the body of the corpus.
DEFAULT_SLICE_BYTES = 8_000_000
DEFAULT_SLICE_OFFSET = 1_000_000
TRAIN_FRACTION = 0.8
VALIDATION_FRACTION = 0.1
ALPHA_GRID = (0.001, 0.01, 0.05, 0.1, 0.5, 1.0)
BIT_ORDERS = (0, 1, 2, 4, 8, 16)
BYTE_ORDERS = (0, 1, 2, 3, 4, 5)
WARM_CALLS = 1000

@dataclass
class Split:
    """Contiguous train/validation/test byte ranges inside the corpus slice."""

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
class Streams:
    """Symbol streams for one representation."""

    name: str
    alphabet_size: int
    steps_per_byte: int
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray

@dataclass
class ModelRecord:
    model: str
    order: int
    status: str = "ok"
    detail: str = ""
    metrics: dict[str, object] = field(default_factory=dict)

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def read_slice(path: Path, offset: int, size: int) -> bytes:
    file_size = path.stat().st_size
    if offset < 0 or size <= 0 or offset + size > file_size:
        raise ValueError(f"slice [{offset}, {offset + size}) does not fit in {path} ({file_size} bytes)")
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

def byte_streams(data: bytes, split: Split) -> Streams:
    values = np.frombuffer(data, dtype=np.uint8)
    return Streams(
        name="byte",
        alphabet_size=256,
        steps_per_byte=1,
        train=values[: split.train_end],
        validation=values[split.train_end : split.validation_end],
        test=values[split.validation_end :],
    )

def bit_streams(byte_stream: Streams) -> Streams:
    """MSB-first bits, verified against tinyai.BitRepresentation semantics."""
    probe = "TinyAI runtime"
    packed = np.frombuffer(probe.encode("utf-8"), dtype=np.uint8)
    if np.unpackbits(packed).tolist() != BitRepresentation().encode(probe):
        raise ValueError("np.unpackbits does not match BitRepresentation semantics")
    train = np.unpackbits(byte_stream.train)
    validation = np.unpackbits(byte_stream.validation)
    test = np.unpackbits(byte_stream.test)
    return Streams(
        name="bit",
        alphabet_size=2,
        steps_per_byte=8,
        train=train,
        validation=validation,
        test=test,
    )

def positional_context_ids(stream: np.ndarray, order: int, alphabet_size: int) -> np.ndarray:
    """Context id that also encodes the position of the predicted bit in its byte.

    A plain N-bit context with N < 8 cannot know where it sits inside a byte.
    The stream starts on a byte boundary, so position = index mod 8.
    """
    base = context_ids_numpy(stream, order, alphabet_size)
    positions = np.arange(order, stream.size, dtype=np.int64) % 8
    return base * 8 + positions

def prepare_contexts(
    stream: np.ndarray, order: int, alphabet_size: int, positional: bool
) -> tuple[np.ndarray, np.ndarray]:
    if positional:
        contexts = positional_context_ids(stream, order, alphabet_size)
    else:
        contexts = context_ids_numpy(stream, order, alphabet_size)
    return contexts, stream[order:].astype(np.int64)

def select_alpha(
    model: ConditionalCounts, contexts: np.ndarray, symbols: np.ndarray
) -> tuple[float, dict[str, float]]:
    scores = {}
    for alpha in ALPHA_GRID:
        scores[str(alpha)] = model.evaluate(contexts, symbols, alpha=alpha).cross_entropy_bits_per_symbol
    best = min(ALPHA_GRID, key=lambda alpha: (scores[str(alpha)], alpha))
    return best, scores

def measure_latency(
    model: ConditionalCounts, contexts: np.ndarray, rng: random.Random
) -> tuple[float, float]:
    """Cold (first single-context call) and warm mean per-call latency, seconds."""
    sample = [int(contexts[rng.randrange(contexts.size)]) for _ in range(WARM_CALLS + 1)]
    start = time.perf_counter()
    model.distribution(sample[0])
    cold = time.perf_counter() - start
    start = time.perf_counter()
    for context_id in sample[1:]:
        model.distribution(context_id)
    warm = (time.perf_counter() - start) / WARM_CALLS
    return cold, warm

def run_model(
    streams: Streams,
    order: int,
    *,
    positional: bool,
    fallback: str,
    seed: int,
) -> ModelRecord:
    label = f"{streams.name}{'+pos' if positional else ''}"
    record = ModelRecord(model=label, order=order)
    rss_before = peak_rss_bytes()
    try:
        train_contexts, train_symbols = prepare_contexts(
            streams.train, order, streams.alphabet_size, positional
        )
        model = ConditionalCounts(
            alphabet_size=streams.alphabet_size, fallback=fallback, use_numpy=True
        )
        with Timer() as train_timer:
            model.fit(train_contexts, train_symbols)
        del train_contexts, train_symbols
        gc.collect()

        validation_contexts, validation_symbols = prepare_contexts(
            streams.validation, order, streams.alphabet_size, positional
        )
        alpha, validation_scores = select_alpha(model, validation_contexts, validation_symbols)
        del validation_contexts, validation_symbols
        gc.collect()

        test_contexts, test_symbols = prepare_contexts(
            streams.test, order, streams.alphabet_size, positional
        )
        with Timer() as test_timer:
            result = model.evaluate(test_contexts, test_symbols, alpha=alpha)
        cold, warm = measure_latency(model, test_contexts, random.Random(seed))
        rss_after = peak_rss_bytes()

        entropy = result.cross_entropy_bits_per_symbol
        bits_per_bit = entropy if streams.name == "bit" else entropy / 8.0
        bits_per_byte = entropy * 8.0 if streams.name == "bit" else entropy
        record.metrics = {
            "alphabet_size": streams.alphabet_size,
            "positional": positional,
            "fallback": fallback,
            "alpha": alpha,
            "validation_cross_entropy_bits_per_symbol": validation_scores,
            "evaluated_symbols": result.evaluated_symbols,
            "cross_entropy_bits_per_symbol": entropy,
            "cross_entropy_bits_per_bit": bits_per_bit,
            "cross_entropy_bits_per_byte": bits_per_byte,
            "top1_accuracy": result.top1_accuracy,
            "unseen_context_fraction": result.unseen_context_fraction,
            "steps_per_byte": streams.steps_per_byte,
            "training_seconds": train_timer.elapsed_seconds,
            "training_symbols": model.training_symbols,
            "test_evaluation_seconds": test_timer.elapsed_seconds,
            "batch_throughput_symbols_per_second": result.evaluated_symbols / test_timer.elapsed_seconds,
            "batch_throughput_bytes_per_second": (
                result.evaluated_symbols / streams.steps_per_byte / test_timer.elapsed_seconds
            ),
            "cold_latency_seconds_per_step": cold,
            "warm_latency_seconds_per_step": warm,
            "model_size_bytes": model.size_bytes(),
            "stored_contexts": model.stored_contexts,
            "stored_entries": model.stored_entries,
            "peak_rss_bytes": rss_after,
            "peak_rss_increase_bytes": max(0, rss_after - rss_before),
        }
        del model, test_contexts, test_symbols
        gc.collect()
    except (MemoryError, ValueError, OverflowError) as error:
        record.status = "failed"
        record.detail = f"{type(error).__name__}: {error}"
        gc.collect()
    return record

def compressor_reference(test_bytes: bytes) -> dict[str, object]:
    with Timer() as zlib_timer:
        zlib_size = len(zlib.compress(test_bytes, 9))
    with Timer() as lzma_timer:
        lzma_size = len(lzma.compress(test_bytes, preset=9))
    count = len(test_bytes)
    return {
        "note": (
            "Reference only, not a like-for-like comparison: these compressors adapt to the "
            "test slice itself and code whole blocks, they are not fixed next-symbol predictors "
            "trained on a disjoint slice."
        ),
        "test_bytes": count,
        "zlib_level9_bits_per_byte": zlib_size * 8 / count,
        "zlib_level9_seconds": zlib_timer.elapsed_seconds,
        "lzma_preset9_bits_per_byte": lzma_size * 8 / count,
        "lzma_preset9_seconds": lzma_timer.elapsed_seconds,
    }

def print_table(records: list[ModelRecord]) -> None:
    header = (
        f"{'model':<10}{'N':>3}{'alpha':>8}{'bits/bit':>10}{'bits/byte':>11}"
        f"{'acc':>8}{'unseen':>9}{'steps/B':>9}{'train s':>9}{'warm us':>9}"
        f"{'size MB':>9}{'contexts':>11}"
    )
    print(header)
    print("-" * len(header))
    for record in records:
        if record.status != "ok":
            print(f"{record.model:<10}{record.order:>3}  FAILED: {record.detail}")
            continue
        m = record.metrics
        print(
            f"{record.model:<10}{record.order:>3}{m['alpha']:>8}"
            f"{m['cross_entropy_bits_per_bit']:>10.4f}{m['cross_entropy_bits_per_byte']:>11.4f}"
            f"{m['top1_accuracy']:>8.4f}{m['unseen_context_fraction']:>9.5f}"
            f"{m['steps_per_byte']:>9}{m['training_seconds']:>9.2f}"
            f"{m['warm_latency_seconds_per_step'] * 1e6:>9.2f}"
            f"{m['model_size_bytes'] / 1e6:>9.2f}{m['stored_contexts']:>11}"
        )

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[2])
    parser.add_argument("--corpus", type=Path, default=Path("data/enwik8"))
    parser.add_argument("--slice-bytes", type=int, default=DEFAULT_SLICE_BYTES)
    parser.add_argument("--slice-offset", type=int, default=DEFAULT_SLICE_OFFSET)
    parser.add_argument("--seed", type=int, default=20250921)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument(
        "--fallback",
        choices=("uniform", "unigram"),
        default="unigram",
        help="how unseen contexts are handled (reported either way)",
    )
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)

    data = read_slice(args.corpus, args.slice_offset, args.slice_bytes)
    split = build_split(args.slice_offset, args.slice_bytes)
    bytes_stream = byte_streams(data, split)
    bits_stream = bit_streams(bytes_stream)

    records: list[ModelRecord] = []
    for order in BYTE_ORDERS:
        records.append(run_model(bytes_stream, order, positional=False, fallback=args.fallback, seed=args.seed))
    for order in BIT_ORDERS:
        records.append(run_model(bits_stream, order, positional=False, fallback=args.fallback, seed=args.seed))
    for order in BIT_ORDERS:
        records.append(run_model(bits_stream, order, positional=True, fallback=args.fallback, seed=args.seed))

    test_bytes = data[split.validation_end :]
    payload = {
        "experiment": "ngram_benchmark",
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": args.corpus.name,
            "path": str(args.corpus),
            "sha256": sha256_file(args.corpus),
            "file_bytes": args.corpus.stat().st_size,
        },
        "split": split.as_dict(),
        "seed": args.seed,
        "alpha_grid": list(ALPHA_GRID),
        "alpha_selected_on": "validation split only",
        "fallback": args.fallback,
        "runtime": runtime_info().as_dict(),
        "baselines": {
            "random_bits_per_bit": 1.0,
            "random_bits_per_byte": 8.0,
            "frequency_baseline": "the order-0 rows of the model table",
        },
        "compressor_reference": compressor_reference(test_bytes),
        "models": [
            {"model": record.model, "order": record.order, "status": record.status,
             "detail": record.detail, **record.metrics}
            for record in records
        ],
        "final_peak_rss_bytes": peak_rss_bytes(),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = args.out / f"ngram_benchmark-{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print_table(records)
    reference = payload["compressor_reference"]
    print(
        f"\nreference (whole test slice, not a predictor): "
        f"zlib-9 {reference['zlib_level9_bits_per_byte']:.4f} bits/byte, "
        f"lzma-9 {reference['lzma_preset9_bits_per_byte']:.4f} bits/byte"
    )
    print("random baseline: 1.0000 bits/bit = 8.0000 bits/byte")
    print(f"raw results: {out_path}")

if __name__ == "__main__":
    main()
