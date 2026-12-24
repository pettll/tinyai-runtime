"""Steps 5b and 5c (experimental): can the input layer save tokens without damage?

5b. False corrections. The Step 5 speller changed correct words it had not seen.
    Adds a broad word list (wordfreq 3.1.1) and a confidence floor. Primary
    metric: share of words changed on CLEAN text. It is an upper bound on damage,
    because CLINC150 contains some genuine typos that deserve repair.
    Selection rule, validation only: lowest word error rate at a 0.10 typo rate
    among settings that change at most 0.10% of clean words.
5c. Lossless compaction (tinyai.compact) over five payload shapes and sizes.

Test queries were already scored once in Step 5; this is their second use.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time
from typing import Any, Sequence

from normalisation_benchmark import (
    DATA, RATES, ROOT, SEED, SELECTION_RATE, add_typos, token_totals, word_error_rate,
)
from tinyai import BagOfWordsNaiveBayes, accuracy, load_clinc150
from tinyai.compact import decode, encode, encode_table, same_value
from tinyai.metrics import git_commit, peak_rss_bytes, runtime_info
from tinyai.normalise import NoisyChannelSpeller
from wordfreq import top_n_list

MAX_CLEAN_CHANGE = 0.001
LEXICON_SIZES = (0, 10_000, 30_000, 100_000, 319_938)
CONFIDENCES = (0.0, 0.5, 0.9)


def shapes(texts: Sequence[str], count: int) -> dict[str, list[dict[str, Any]]]:
    """Synthetic records around real query text, seeded."""
    rng = random.Random(SEED)
    flat = [
        {"id": n, "channel": rng.choice(["chat", "email", "phone"]), "priority": rng.randint(1, 5),
         "resolved": rng.random() < 0.5, "message": rng.choice(texts)}
        for n in range(count)
    ]
    extras = [f"field_{i}" for i in range(12)]
    return {
        "flat": flat,
        "sparse": [
            {**r, **{k: rng.randint(0, 99) for k in extras if rng.random() < 0.15}} for r in flat
        ],
        "nested": [
            {"id": r["id"], "message": r["message"],
             "customer": {"tier": rng.choice(["gold", "silver"]), "address": {"city": "London", "zip": "01234"}},
             "items": [{"sku": f"A{rng.randint(100, 999)}", "qty": rng.randint(1, 5)} for _ in range(rng.randint(1, 3))]}
            for r in flat
        ],
        "all_different_keys": [{f"k{n}_{i}": rng.randint(0, 99) for i in range(4)} for n in range(count)],
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokeniser-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--typo-seeds", type=int, default=5)
    args = parser.parse_args(argv)
    tokens = lambda texts: token_totals(texts, args.tokeniser_dir)  # noqa: E731

    splits = load_clinc150(DATA)
    train = [e.text for e in splits.train]
    validation = [e.text for e in splits.validation]
    clean = [e.text for e in splits.test]
    truth = [e.intent for e in splits.test]
    model = BagOfWordsNaiveBayes(alpha=0.05, use_numpy=True).fit(splits.train, splits.labels)

    def build(size: int, confidence: float) -> NoisyChannelSpeller:
        return NoisyChannelSpeller(
            context_weight=0.9, min_count=2, min_confidence=confidence,
            lexicon=frozenset(top_n_list("en", size)) if size else frozenset(),
        ).fit(train)

    noisy_validation = add_typos(validation, SELECTION_RATE, SEED + 1)
    curve = []
    for size in LEXICON_SIZES:
        for confidence in CONFIDENCES:
            speller = build(size, confidence)
            curve.append({
                "lexicon": size, "min_confidence": confidence,
                "clean_change": word_error_rate([speller.correct(t) for t in validation], validation),
                "noisy_wer": word_error_rate([speller.correct(t) for t in noisy_validation], validation),
            })
    allowed = [r for r in curve if r["clean_change"] <= MAX_CLEAN_CHANGE]
    best = min(allowed, key=lambda r: r["noisy_wer"])
    spellers = {"step5": build(0, 0.0), "safe": build(int(best["lexicon"]), best["min_confidence"])}

    rows = []
    for rate in RATES:
        for seed in range(args.typo_seeds if rate else 1):
            noisy = add_typos(clean, rate, SEED + 100 + seed)
            for name in ("raw", *spellers):
                texts = noisy if name == "raw" else [spellers[name].correct(t) for t in noisy]
                rows.append({
                    "typo_rate": rate, "seed": seed, "variant": name,
                    "wer": word_error_rate(texts, clean),
                    "accuracy": accuracy(truth, [model.predict(t).choice for t in texts]),
                    "tokens": tokens(texts),
                })
    changed = sorted({
        (a, b) for t in clean for a, b in zip(t.split(), spellers["safe"].correct(t).split()) if a != b
    })

    compaction = []
    for count in (1, 3, 50):
        for name, records in shapes(clean, count).items():
            start = time.perf_counter()
            chosen = encode(records)
            seconds = time.perf_counter() - start
            table = encode_table(records)
            assert table is not None and same_value(decode(chosen), records) and same_value(decode(table), records)
            compaction.append({
                "shape": name, "records": count, "encode_seconds": seconds,
                "chosen": "table" if chosen == table else "json",
                "json_indented": tokens([json.dumps(records, indent=2, ensure_ascii=False)]),
                "json_compact": tokens([json.dumps(records, separators=(",", ":"), ensure_ascii=False)]),
                "table": tokens([table]), "encode": tokens([chosen]),
            })

    record = {
        "experiment": "safe_normalisation_benchmark", "commit": git_commit(),
        "runtime": asdict(runtime_info()), "seed": SEED, "typo_seeds": args.typo_seeds,
        "selection_curve": curve, "selected": best, "rows": rows,
        "clean_changes": changed, "compaction": compaction, "peak_rss_bytes": peak_rss_bytes(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"safe_normalisation_benchmark-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    path.write_text(json.dumps(record, indent=2))

    for r in curve:
        print(f"{r['lexicon']:>7} {r['min_confidence']:.1f} clean {r['clean_change']:.5f} noisy {r['noisy_wer']:.5f}")
    print("selected", best)
    for rate in RATES:
        for name in ("raw", *spellers):
            some = [r for r in rows if r["typo_rate"] == rate and r["variant"] == name]
            mean = [sum(f(r) for r in some) / len(some) for f in (
                lambda r: r["wer"], lambda r: r["accuracy"], *(lambda r, k=k: r["tokens"][k] for k in some[0]["tokens"]))]
            print(f"{rate:.2f} {name:<6}" + " ".join(f"{m:10.4f}" for m in mean))
    print(len(changed), changed)
    for r in compaction:
        print(r["records"], r["shape"], r["chosen"], [r[k]["o200k_base"] for k in ("json_indented", "json_compact", "table", "encode")],
              [r[k]["claude_legacy"] for k in ("json_indented", "json_compact", "table", "encode")], f"{r['encode_seconds'] * 1e6:.0f} us")
    print(f"peak rss {peak_rss_bytes() / 1e6:.0f} MB", path)


if __name__ == "__main__":
    main()
