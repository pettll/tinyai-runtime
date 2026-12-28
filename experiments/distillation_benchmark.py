"""Step 11 (experimental): labels written by a large model.

A 7B model marks the fields of requests whose human labels are hidden from it,
and the small tagger is trained on its answers. An established technique
(knowledge distillation, language models as annotators); see docs/research.md,
Step 11, for sources and the full plan. This is part A, labelling.

Fixed before any test request is scored:

  Primary: micro-F1 (exact value, case ignored) of ``distilled`` minus
  ``human``, both with 500 pool requests per kind, counts added over five
  training seeds, 95% interval from 10,000 paired resamples of requests.
  Rule: the labels are good enough if ``distilled`` is less than 5 points behind.
  Met: recommend this way of labelling and plan part B, in which the model also
  writes the requests. Not met: keep the advice of Step 7b, and no part B.
  Secondary: against the teacher and ``self``; how many human labels the
  teacher's are worth; the cost of finding values in the text; the teacher's
  score on the pool; time and memory.

The teacher, its prompt and its ten examples per kind are those of Step 7b.
Nothing is chosen here, so no development run is needed.

  python experiments/distillation_benchmark.py label MODEL.gguf --timing
  python experiments/distillation_benchmark.py label MODEL.gguf
  python experiments/distillation_benchmark.py score

``--dry-run`` checks the harness on development requests with a stand-in for the
teacher. It never touches the test requests.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import json
from math import exp, log
from pathlib import Path
import random
import statistics
import time
from typing import Any, Callable, Sequence

from comprehension_benchmark import ROOT, file_sha256
from extract_benchmark import BLANK, FIELDS, LLM_PROMPT, MISSING, checked, clean, f1, load, read, summarise, tally
from fewshot_benchmark import CHOSEN as SHOTS
from fewshot_benchmark import answer, examples
from tinyai.metrics import git_commit, peak_rss_bytes, runtime_info
from tinyai.tagger import Span, SpanTagger, locate_values

SEED = 20251228
TEST_PER_KIND, POOL_PER_KIND = 100, 500
SIZES = (50, 100, 200, 500)
TRAINING_SEEDS = range(5)
EPOCHS = 8
LIMIT = 0.05
MODEL_SHA256 = (  # the two files of Step 5d
    "dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db",
    "539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a",
)
Row = dict[str, Any]
Labelled = tuple[str, list[Span]]
Teacher = Callable[[Row], tuple[str, int]]


def norm(text: str) -> str:
    return text.strip().lower()


def row(kind: str, split: str, text: str, spans: Sequence[Span]) -> Row:
    return {"intent": kind, "split": split, "text": text, "spans": list(spans), "gold": {s.field: text[s.start:s.end] for s in spans}}


def split_requests() -> tuple[list[Row], list[Row]]:
    """Test and pool, both from the training files and with no text in common.

    Development requests, prompt examples and validation texts are left out.
    """
    shots, held = examples(SHOTS), {norm(i["text"]) for i in load("dev", 30)[0]}
    for kind in FIELDS:
        held |= {norm(t) for t, _ in read(kind, "validate")} | {norm(t) for t, _ in shots[kind]}
    test, pool = [], []
    for number, kind in enumerate(FIELDS):
        unique: dict[str, Labelled] = {}
        for text, spans in read(kind, "train"):
            if norm(text) not in held:
                unique.setdefault(norm(text), (text, spans))
        held |= set(unique)
        rows = list(unique.values())
        random.Random(SEED + number).shuffle(rows)
        test += [row(kind, "test", *r) for r in rows[:TEST_PER_KIND]]
        pool += [row(kind, "pool", *r) for r in rows[TEST_PER_KIND:TEST_PER_KIND + POOL_PER_KIND]]
    assert len(test) == TEST_PER_KIND * len(FIELDS) and len(pool) == POOL_PER_KIND * len(FIELDS)
    return test, pool


def dry_requests() -> tuple[list[Row], list[Row]]:
    """Development requests as the test, and a small part of the real pool."""
    dev = [{**i, "split": "test", "spans": []} for i in load("dev", 30)[0]]
    pool = split_requests()[1]
    return dev, [r for k in FIELDS for r in [p for p in pool if p["intent"] == k][:max(SIZES[:2])]]


def parse(kind: str, reply: str) -> dict[str, str]:
    """Field values in a reply, read as in Step 7b."""
    try:
        values = json.loads(reply[reply.index("{"): reply.rindex("}") + 1])
    except ValueError:  # no JSON, or cut off
        return {}
    return {slot: str(values[n]) for slot, (n, _) in FIELDS[kind][1].items() if values.get(n) is not None and clean(str(values[n])) not in BLANK}


def model_files(path: Path) -> list[Path]:
    first = "-00001-of-00002"
    return [path, path.with_name(path.name.replace(first, "-00002-of-00002"))] if first in path.name else [path]


def make_teacher(path: Path, threads: int) -> tuple[Teacher, Row]:
    hashes = tuple(file_sha256(p) for p in model_files(path))
    if hashes != MODEL_SHA256:
        raise SystemExit(f"not the model of Step 5d: {hashes}")
    import llama_cpp
    llm = llama_cpp.Llama(str(path), n_ctx=4096, n_threads=threads, n_gpu_layers=0, seed=SEED, verbose=False)
    shots = examples(SHOTS)

    def ask(item: Row) -> tuple[str, int]:
        kind = item["intent"]
        what, fields = FIELDS[kind]
        messages = [{"role": "system", "content": LLM_PROMPT.format(
            what=what, missing=MISSING["leave out"], fields="\n".join(f"- {n}: {d}" for n, d in fields.values()))}]
        for shot, spans in shots[kind]:
            messages += [{"role": "user", "content": shot.strip()}, {"role": "assistant", "content": answer(kind, shot, spans)}]
        done = llm.create_chat_completion([*messages, {"role": "user", "content": item["text"].strip()}], temperature=0.0, max_tokens=256)
        return done["choices"][0]["message"]["content"] or "", done["usage"]["completion_tokens"]
    return ask, {"model_sha256": hashes, "threads": threads, "llama_cpp_python": llama_cpp.__version__, "gpu_offload_built_in": llama_cpp.llama_supports_gpu_offload()}


def make_stand_in() -> tuple[Teacher, Row]:
    """Human labels with one in five values left out and one in ten reworded."""
    rng = random.Random(SEED)

    def ask(item: Row) -> tuple[str, int]:
        names = FIELDS[item["intent"]][1]
        kept = {names[k][0]: v + " again" if rng.random() < 0.1 else v for k, v in item["gold"].items() if rng.random() > 0.2}
        return "Here it is: " + json.dumps(kept), 0
    return ask, {"stand_in": True}


def label(items: Sequence[Row], teacher: Teacher, path: Path) -> list[Row]:
    """One line per request, saved as it goes, so that a stopped run carries on."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = path.read_text().splitlines(keepends=True) if path.exists() else []
    if lines and not lines[-1].endswith("\n"):  # stopped while writing
        lines.pop()
        path.write_text("".join(lines))
    done = [json.loads(line) for line in lines]
    for old, item in zip(done, items):
        if (old["intent"], old["split"], old["text"]) != (item["intent"], item["split"], item["text"]):
            raise SystemExit(f"{path} holds other requests")
    with path.open("a") as out:
        for item in items[len(done):]:
            start = time.perf_counter()
            reply, tokens = teacher(item)
            new = {k: item[k] for k in ("intent", "split", "text")}
            new |= {"reply": reply, "output_tokens": tokens, "seconds": time.perf_counter() - start, "peak_rss_bytes": peak_rss_bytes()}
            out.write(json.dumps(new, ensure_ascii=False) + "\n")
            out.flush()
            done.append(new)
            if len(done) % 50 == 0:
                print(f"{len(done)}/{len(items)}", flush=True)
    return done


def fit_and_mark(job: tuple[int, dict[str, list[Labelled]], list[tuple[str, str]]]) -> tuple[list[dict[str, str]], float, float, int]:
    """Train one tagger per kind and mark ``requests``; also training and marking seconds."""
    seed, training, requests = job
    start = time.perf_counter()
    models = {kind: SpanTagger(epochs=EPOCHS, seed=seed).fit(rows) for kind, rows in training.items()}
    trained = time.perf_counter()
    found = []
    for kind, text in requests:
        marks: dict[str, str] = {}
        for span in models[kind].predict(text):
            marks.setdefault(span.field, text[span.start:span.end])
        found.append(marks)
    return found, trained - start, time.perf_counter() - trained, sum(m.parameters for m in models.values())


def per_request(runs: Sequence[Sequence[Row]]) -> list[tuple[int, ...]]:
    """Right, found and gold counts of each request, added over training seeds."""
    return [tuple(map(sum, zip(*(tally([r]) for r in same)))) for same in zip(*runs, strict=True)]


def difference(first: Sequence[tuple[int, ...]], second: Sequence[tuple[int, ...]], draws: int = 10_000) -> Row:
    """F1(first) - F1(second) with a 95% interval, resampling requests in pairs."""
    def gap(sample: Sequence[tuple[tuple[int, ...], tuple[int, ...]]]) -> float:
        totals = [sum(column) for column in zip(*(a + b for a, b in sample))]
        return f1(*totals[:3]) - f1(*totals[3:])
    pairs, rng = list(zip(first, second, strict=True)), random.Random(SEED)
    found = sorted(gap(rng.choices(pairs, k=len(pairs))) for _ in range(draws))
    return {"difference": gap(pairs), "low": found[int(0.025 * draws)], "high": found[int(0.975 * draws)]}


def worth(score: float, curve: Sequence[tuple[int, float]]) -> str:
    """Human labels per kind with the same F1, read between points on a log scale."""
    if score < curve[0][1]:
        return f"fewer than {curve[0][0]}"
    for (few, low), (many, high) in zip(curve, curve[1:]):
        if low <= score <= high:
            part = (score - low) / (high - low) if high > low else 0.0
            return f"about {exp(log(few) + part * (log(many) - log(few))):.0f}"
    return f"more than {curve[-1][0]}"


def score(test: Sequence[Row], pool: Sequence[Row], labels: Sequence[Row], sizes: Sequence[int]) -> Row:
    asked = [*test, *pool]
    if [(r["split"], r["text"]) for r in labels] != [(r["split"], r["text"]) for r in asked]:
        raise SystemExit("the labels are missing or belong to other requests; run `label` first")
    answers = [{**item, "found": parse(item["intent"], got["reply"]), "output_tokens": got["output_tokens"], "seconds": got["seconds"]}
               for item, got in zip(asked, labels)]
    on_test, on_pool = answers[:len(test)], answers[len(test):]
    shots = {k: [(t, list(s)) for t, s in rows] for k, rows in examples(SHOTS).items()}
    requests = [(r["intent"], r["text"]) for r in test]
    places = [locate_values(r["text"], r["found"]) for r in on_pool]
    matched = [locate_values(r["text"], r["gold"]) for r in pool]

    def training(labelled: Sequence[Labelled], size: int) -> dict[str, list[Labelled]]:
        rows = {k: list(v) for k, v in shots.items()}
        for kind in FIELDS:
            rows[kind] += [new for new, item in zip(labelled, pool) if item["intent"] == kind][:size]
        return rows

    texts = [r["text"] for r in pool]
    sources = {
        "human": [(r["text"], r["spans"]) for r in pool],
        "distilled": [(t, s) for t, (s, _) in zip(texts, places)],
        "human-matched": [(t, s) for t, (s, _) in zip(texts, matched)],
    }
    # `self`: the tagger trained on the ten examples labels the pool (seed 0).
    first = {k: SpanTagger(epochs=EPOCHS, seed=0).fit(rows) for k, rows in shots.items()}
    sources["self"] = [(r["text"], first[r["intent"]].predict(r["text"])) for r in pool]
    top = max(sizes)
    arms = {"human-10": training([], 0)}
    arms |= {f"{name}-{size}": training(sources[name], size) for name in ("human", "distilled") for size in sizes}
    arms |= {f"{name}-{top}": training(sources[name], top) for name in ("self", "human-matched")}

    names = [name for name in arms for _ in TRAINING_SEEDS]
    jobs = [(seed, rows, requests) for rows in arms.values() for seed in TRAINING_SEEDS]
    with ProcessPoolExecutor(4) as workers:
        results = list(workers.map(fit_and_mark, jobs))
    counts: dict[str, list[tuple[int, ...]]] = {"teacher": per_request([checked(on_test)])}
    systems: Row = {"teacher": summarise(checked(on_test)), "teacher-unchecked": summarise(on_test)}
    for name in arms:
        mine = [result for owner, result in zip(names, results) if owner == name]
        runs = [[{**r, "found": f} for r, f in zip(test, found)] for found, *_ in mine]
        counts[name] = per_request(runs)
        systems[name] = {
            "f1": f1(*map(sum, zip(*counts[name]))), "f1_by_seed": [f1(*tally(run)) for run in runs],
            "training_seconds": statistics.median(m[1] for m in mine),
            "mean_seconds_per_request": statistics.median(m[2] for m in mine) / len(test),
            "parameters": [m[3] for m in mine], "found": [f for f, *_ in mine],
        }

    main_arm, target = f"distilled-{top}", f"human-{top}"
    comparisons = {f"{a} minus {b}": difference(counts[a], counts[b]) for a, b in (
        (main_arm, target), (main_arm, "teacher"), (main_arm, f"self-{top}"), (f"self-{top}", "human-10"), (target, f"human-matched-{top}"))}
    primary = comparisons[f"{main_arm} minus {target}"]
    curve = [(SHOTS, systems["human-10"]["f1"])] + [(SHOTS + s, systems[f"human-{s}"]["f1"]) for s in sizes]
    wrong, total = Counter(), Counter()
    for r in checked(on_pool):
        for field in {*r["gold"], *r["found"]}:
            total[r["intent"], field] += 1
            wrong[r["intent"], field] += clean(r["gold"].get(field, "")) != clean(r["found"].get(field, ""))
    return {
        "primary": primary, "rule_met": primary["difference"] > -LIMIT, "comparisons": comparisons,
        "worth_in_human_labels_per_kind": worth(systems[main_arm]["f1"], curve), "systems": systems,
        "teacher_on_pool": summarise(checked(on_pool)),
        "teacher_on_pool_wrong_by_field": {f"{k}.{f}": [wrong[k, f], n] for (k, f), n in total.most_common()},
        "values_without_a_place": {"teacher": sum(len(lost) for _, lost in places), "of": sum(len(r["found"]) for r in on_pool),
                                   "human": sum(len(lost) for _, lost in matched), "of_human": sum(len(r["gold"]) for r in pool)},
        "teacher_answers_on_test": [r["found"] for r in on_test],
        "labelling_seconds": sum(r["seconds"] for r in on_pool), "teacher_peak_rss_bytes": max(r["peak_rss_bytes"] for r in labels),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["label", "score"])
    parser.add_argument("model", type=Path, nargs="?", help="first model file, for `label`")
    parser.add_argument("--timing", action="store_true", help="time 20 development requests and stop")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    test, pool = dry_requests() if args.dry_run else split_requests()
    name = "distillation-dry-run" if args.dry_run else "distillation"
    saved = args.out / f"{name}-labels.jsonl"
    about = saved.with_suffix(".info.json")
    if args.step == "label":
        if not args.dry_run and args.model is None:
            parser.error("`label` needs a model file")
        teacher, info = make_stand_in() if args.dry_run else make_teacher(args.model, args.threads)
        if args.timing:
            items = load("dev", 30)[0][:20]
            teacher(items[0])  # the first call also reads the prompt
            seconds = []
            for item in items:
                start = time.perf_counter()
                teacher(item)
                seconds.append(time.perf_counter() - start)
            hours = statistics.mean(seconds) * (len(test) + len(pool)) / 3600
            print(f"median {statistics.median(seconds):.2f} s, about {hours:.1f} h in all, peak {peak_rss_bytes() / 2**20:.0f} MiB")
            return
        args.out.mkdir(parents=True, exist_ok=True)
        about.write_text(json.dumps({**info, "commit": git_commit(), "runtime": asdict(runtime_info())}, indent=2))
        label([*test, *pool], teacher, saved)
        print(saved)
        return
    if not saved.exists():
        raise SystemExit("run `label` first")
    labels = [json.loads(line) for line in saved.read_text().splitlines()]
    results = score(test, pool, labels, SIZES[:2] if args.dry_run else SIZES)
    path = args.out / f"{name}_benchmark-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    path.write_text(json.dumps({
        "experiment": "distillation_benchmark", "dry_run": args.dry_run, "seed": SEED, "commit": git_commit(), "runtime": asdict(runtime_info()),
        "test_requests": len(test), "pool_requests": len(pool), "teacher": json.loads(about.read_text()), **results,
        "labels_sha256": file_sha256(saved), "requests": [{k: r[k] for k in ("intent", "text", "gold")} for r in test],
    }, indent=2, ensure_ascii=False))
    for system, values in results["systems"].items():
        print(f"{system:20} F1 {values['f1']:.3f}")
    for pair, d in results["comparisons"].items():
        print(f"{pair}: {d['difference']:+.3f} (95% {d['low']:+.3f} to {d['high']:+.3f})")
    print("worth in human labels per kind:", results["worth_in_human_labels_per_kind"])
    print("rule met:", results["rule_met"], "(dry run: means nothing)" if args.dry_run else "")
    print(path)


if __name__ == "__main__":
    main()
