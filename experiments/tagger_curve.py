"""Step 7 (exploratory): how many labelled requests does the tagger need?

Not part of the plan fixed for step 7. It trains on nested random subsets of the
training requests and scores the same 210 test requests, five subsets per size.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import random
import statistics

from comprehension_benchmark import ROOT
from extract_benchmark import FIELDS, SEED, load, make_tagger, summarise
from tinyai.metrics import git_commit

SIZES = (5, 10, 20, 50, 100, 200, 500, 1000)


def main() -> None:
    items, training = load("test", 30)
    orders = [random.Random(SEED + run) for run in range(5)]
    shuffled = [{intent: rng.sample(training[intent], len(training[intent])) for intent in FIELDS} for rng in orders]
    results = []
    for size in SIZES:
        scores = []
        for rows in shuffled:
            run, info = make_tagger({intent: rows[intent][:size] for intent in FIELDS}, "8 epochs")
            found = [{**item, "found": run(item["intent"], item["text"])[0], "output_tokens": 0, "seconds": 0.0} for item in items]
            scores.append(summarise(found)["f1"])
        results.append({"requests_per_intent": size, "f1": scores, "parameters_last": info["parameters"]})
        print(size, f"mean {statistics.mean(scores):.3f}  min {min(scores):.3f}  max {max(scores):.3f}", flush=True)
    path = ROOT / "results" / f"tagger_curve-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    path.write_text(json.dumps({"experiment": "tagger_curve", "commit": git_commit(), "seed": SEED, "results": results}, indent=2))
    print(path)


if __name__ == "__main__":
    main()
