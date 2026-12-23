"""Step 5 (experimental): does repairing or re-encoding input save LLM tokens?

Question: before text reaches a token-billed model, which transformations lower
the token count, and what do they do to the meaning?
Unit of prediction: word (spelling repair), intent (meaning check).

Three parts:
  A. Typed queries. CLINC150 with seeded synthetic typos, raw versus repaired
     versus compacted. Meaning is checked with the locked Step 3c naive Bayes
     (alpha 0.05, fitted on clean train). It is a proxy, NOT an LLM.
  B. Encoding layer. The same queries as base64, hex and deflate+base64.
  C. Structured payloads. The same 50 records as indented JSON, compact JSON
     and TSV. Compact JSON and TSV are checked to round-trip exactly.

Spelling tunables are selected on validation only; test is scored once.
"""
from __future__ import annotations

import argparse
import base64
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Callable, Sequence
import zlib

from tinyai import BagOfWordsNaiveBayes, IntentExample, accuracy, load_clinc150, macro_f1
from tinyai.metrics import git_commit, peak_rss_bytes, runtime_info
from tinyai.normalise import ALPHABET, NoisyChannelSpeller

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "clinc150" / "data_full.json"
SEED = 20250921
RATES = (0.0, 0.05, 0.10, 0.20)
SELECTION_RATE = 0.10
STOP_WORDS = frozenset(
    "a an the is are was were be been am do does did to of for in on at my me i you your it "
    "this that please can could would will".split()
)
APOSTROPHES = {
    "whats": "what's", "im": "I'm", "ive": "I've", "dont": "don't", "cant": "can't",
    "isnt": "isn't", "didnt": "didn't", "doesnt": "doesn't", "wheres": "where's",
    "hows": "how's", "thats": "that's", "id": "I'd", "i": "I",
}
QUESTION = frozenset(
    "what what's how how's who when where where's why which is are can could do does did will would".split()
)


def add_typos(texts: Sequence[str], rate: float, seed: int) -> list[str]:
    """One random edit in each word of 4+ letters, with probability ``rate``."""
    rng = random.Random(seed)

    def corrupt(match: re.Match[str]) -> str:
        word = match.group()
        if rng.random() >= rate:
            return word
        i = rng.randrange(len(word))
        kind = rng.choice(("delete", "transpose", "replace", "insert"))
        if kind == "delete":
            return word[:i] + word[i + 1:]
        if kind == "transpose":
            i = min(i, len(word) - 2)
            return word[:i] + word[i + 1] + word[i] + word[i + 2:]
        letter = rng.choice(ALPHABET)
        return word[:i] + letter + word[i + (kind == "replace"):]

    return [re.sub(r"[a-z]{4,}", corrupt, text) for text in texts]


def word_error_rate(candidate: Sequence[str], reference: Sequence[str]) -> float:
    """Share of whitespace words that differ (no transformation here splits words)."""
    wrong = total = 0
    for left, right in zip(candidate, reference, strict=True):
        for a, b in zip(left.split(), right.split(), strict=True):
            wrong += a != b
            total += 1
    return wrong / total


def polish(text: str) -> str:
    """Surface grammar: apostrophes, pronoun case, sentence case, final mark."""
    words = [APOSTROPHES.get(word, word) for word in text.split()]
    mark = "" if text[-1:] in ".?!" else ("?" if words[0].lower() in QUESTION else ".")
    joined = " ".join(words)
    return joined[:1].upper() + joined[1:] + mark


def drop_stop_words(text: str) -> str:
    return " ".join(w for w in text.split() if w not in STOP_WORDS) or text


def drop_vowels(text: str) -> str:
    return re.sub(r"(?<=[a-z])[aeiou](?=[a-z])", "", text)


def deflate64(text: str) -> str:
    return base64.b64encode(zlib.compress(text.encode(), 9)).decode()


def count_tokens(texts: Sequence[str], directory: Path) -> dict[str, list[int]]:
    done = subprocess.run(
        ["node", str(ROOT / "scripts" / "count_tokens.mjs"), str(directory)],
        input=json.dumps(list(texts)), capture_output=True, text=True, check=True,
    )
    return json.loads(done.stdout)


def token_totals(texts: Sequence[str], directory: Path) -> dict[str, int]:
    return {name: sum(counts) for name, counts in count_tokens(texts, directory).items()}


def payloads(examples: Sequence[IntentExample]) -> dict[str, str]:
    records = [
        {"id": n, "channel": "chat", "intent": e.intent, "message": e.text}
        for n, e in enumerate(examples)
    ]
    compact = json.dumps(records, separators=(",", ":"))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, records[0].keys(), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    table = buffer.getvalue()
    back = [{**r, "id": int(r["id"])} for r in csv.DictReader(io.StringIO(table), delimiter="\t")]
    if json.loads(compact) != records or back != records:
        raise RuntimeError("payload encoding did not round-trip")
    return {"json_indented": json.dumps(records, indent=2), "json_compact": compact, "tsv": table}


def select_speller(train: Sequence[str], validation: Sequence[str]) -> tuple[NoisyChannelSpeller, list[dict[str, float]]]:
    noisy = add_typos(validation, SELECTION_RATE, SEED + 1)
    curve: list[dict[str, float]] = []
    best: tuple[float, NoisyChannelSpeller] | None = None
    for min_count in (1, 2, 5, 10):
        for weight in (0.0, 0.5, 0.9, 0.99):
            speller = NoisyChannelSpeller(context_weight=weight, min_count=min_count).fit(train)
            error = word_error_rate([speller.correct(t) for t in noisy], validation)
            curve.append({"min_count": min_count, "context_weight": weight, "validation_wer": error})
            if best is None or error < best[0]:
                best = (error, speller)
    assert best is not None
    return best[1], curve


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--tokeniser-dir", type=Path, required=True, help="directory with node_modules")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--typo-seeds", type=int, default=5)
    args = parser.parse_args(argv)

    splits = load_clinc150(args.data)
    train = [e.text for e in splits.train]
    clean = [e.text for e in splits.test]
    truth = [e.intent for e in splits.test]
    model = BagOfWordsNaiveBayes(alpha=0.05, use_numpy=True).fit(splits.train, splits.labels)

    speller, curve = select_speller(train, [e.text for e in splits.validation])
    start = time.perf_counter()
    speller = NoisyChannelSpeller(
        context_weight=speller.context_weight, min_count=speller.min_count
    ).fit(train)
    fit_seconds = time.perf_counter() - start

    def score(texts: Sequence[str]) -> dict[str, object]:
        predicted = [model.predict(t).choice for t in texts]
        return {
            "accuracy": accuracy(truth, predicted),
            "macro_f1": macro_f1(truth, predicted, splits.labels),
            "tokens": token_totals(texts, args.tokeniser_dir),
            "characters": sum(map(len, texts)),
        }

    variants: dict[str, Callable[[str], str]] = {
        "raw": lambda t: t,
        "spelling": speller.correct,
        "spelling+polish": lambda t: polish(speller.correct(t)),
        "spelling+stop_words_dropped": lambda t: drop_stop_words(speller.correct(t)),
        "vowels_dropped": drop_vowels,
    }
    queries = []
    for rate in RATES:
        for seed in range(args.typo_seeds if rate else 1):
            noisy = add_typos(clean, rate, SEED + 100 + seed)
            for name, transform in variants.items():
                texts = [transform(t) for t in noisy]
                row: dict[str, object] = {"typo_rate": rate, "seed": seed, "variant": name, **score(texts)}
                if name in ("raw", "spelling"):
                    row["wer"] = word_error_rate(texts, clean)
                queries.append(row)

    encodings = {
        name: token_totals([encode(t) for t in clean], args.tokeniser_dir)
        for name, encode in {
            "plain": lambda t: t,
            "base64": lambda t: base64.b64encode(t.encode()).decode(),
            "hex": lambda t: t.encode().hex(),
            "deflate+base64": deflate64,
        }.items()
    }
    joined = "\n".join(clean)  # one long document: the best case for compression
    encodings["document_plain"] = token_totals([joined], args.tokeniser_dir)
    encodings["document_deflate+base64"] = token_totals([deflate64(joined)], args.tokeniser_dir)

    sample = random.Random(SEED).sample(list(splits.test), 50)
    structured = {k: token_totals([v], args.tokeniser_dir) for k, v in payloads(sample).items()}

    noisy = add_typos(clean, SELECTION_RATE, SEED + 100)
    fresh = NoisyChannelSpeller(context_weight=speller.context_weight, min_count=speller.min_count).fit(train)
    start = time.perf_counter()
    fresh.correct(noisy[0])
    cold = time.perf_counter() - start
    start = time.perf_counter()
    for text in noisy:
        fresh.correct(text)
    warm = (time.perf_counter() - start) / len(noisy)

    record = {
        "experiment": "normalisation_benchmark",
        "commit": git_commit(),
        "runtime": asdict(runtime_info()),
        "tokenisers": "gpt-tokenizer 4.1.2 (o200k_base, cl100k_base); @anthropic-ai/tokenizer 0.0.4 (claude_legacy)",
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "seed": SEED,
        "typo_seeds": args.typo_seeds,
        "speller": {
            "min_count": speller.min_count, "context_weight": speller.context_weight,
            "vocabulary": speller.vocabulary_size, "stored_entries": speller.stored_entries,
            "fit_seconds": fit_seconds, "cold_seconds": cold, "warm_seconds_per_query": warm,
            "selection_curve": curve,
        },
        "queries": queries, "encodings": encodings, "structured": structured,
        "peak_rss_bytes": peak_rss_bytes(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = args.out / f"normalisation_benchmark-{stamp}.json"
    path.write_text(json.dumps(record, indent=2))

    print(f"speller {record['speller'] | {'selection_curve': '...'}}")
    print(f"peak rss {peak_rss_bytes() / 1e6:.1f} MB")
    print(f"{'rate':>5} {'variant':<29}{'wer':>8}{'acc':>8}{'f1':>8}{'o200k':>9}{'cl100k':>9}{'claude':>9}{'chars':>9}")
    for rate in RATES:
        for name in variants:
            rows = [r for r in queries if r["typo_rate"] == rate and r["variant"] == name]
            mean = lambda f: sum(f(r) for r in rows) / len(rows)  # noqa: E731
            wer = f"{mean(lambda r: r['wer']):8.4f}" if "wer" in rows[0] else " " * 8
            tokens = "".join(f"{mean(lambda r: r['tokens'][k]):9.0f}" for k in rows[0]["tokens"])
            print(f"{rate:5.2f} {name:<29}{wer}{mean(lambda r: r['accuracy']):8.4f}{mean(lambda r: r['macro_f1']):8.4f}{tokens}{mean(lambda r: r['characters']):9.0f}")
    for title, block in (("encodings", encodings), ("structured", structured)):
        print(title)
        for name, totals in block.items():
            print(f"  {name:<26}{totals}")
    print(path)


if __name__ == "__main__":
    main(sys.argv[1:])
