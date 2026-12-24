"""Step 7c (experimental): two small predictors doing one whole job.

``tinyai.reader`` picks the kind of request, or "none of these", and then marks
the fields. Requests: the 490 SNIPS validation requests that steps 7 and 7b did
not use. Off-topic: the 1,000 ``oos_test`` requests of CLINC150, whose subjects
are in no training data here. Off-topic training examples come from CLINC150
``train``, without the subjects that overlap with SNIPS (OVERLAP).

Fixed before any test request was read. Options are chosen on 700 requests held out
of the SNIPS training files and the 200 ``oos_train`` and ``oos_val`` requests,
then set in CHOSEN. A confidence limit, word pairs and the check that the
tagger found something were added after a first look at practice results, where
14 of 100 off-topic requests were accepted.

  Rule: the composition works if
    1. its field F1 is less than 2 points below the taggers told the right kind;
    2. it refuses at least 90% of off-topic requests;
    3. it refuses at most 2% of real ones.
  Secondary: one tagger for all kinds, with no classifier; time, memory, size;
  and Qwen2.5 7B doing the whole job in one prompt with ten examples per kind,
  on 70 of the real and 30 of the off-topic requests.

A field counts only if the kind is right as well.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Sequence

from comprehension_benchmark import ROOT, file_sha256
from extract_benchmark import BLANK, FIELDS, SEED, clean, load, read, summarise
from fewshot_benchmark import examples as few_examples
from tinyai import load_clinc150
from tinyai.metrics import git_commit, peak_rss_bytes, runtime_info
from tinyai.reader import Request, RequestReader
from tinyai.tagger import SpanTagger

CLINC = ROOT / "data" / "clinc150" / "data_full.json"
OVERLAP = {
    "weather", "play_music", "update_playlist", "what_song", "next_song", "restaurant_reservation", "restaurant_suggestion",
    "restaurant_reviews", "accept_reservations", "confirm_reservation", "cancel_reservation", "how_busy",
}
LIMITS = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
OPTIONS = [(alpha, count, limit) for alpha in (0.1, 1.0) for count in (5000, 13800) for limit in LIMITS]
# On practice data: 190 of 200 off-topic requests refused, and 12 of 700 real ones.
CHOSEN: tuple[float, int, float] = (1.0, 13800, 0.6)


def norm(text: str) -> str:
    return " ".join(text.lower().split())


def training() -> list[Request]:
    held = {norm(i["text"]) for i in load("dev", 30)[0]} | {norm(t) for k in FIELDS for t, _ in read(k, "validate")}
    return [Request(t, k, tuple(s)) for k in FIELDS for t, s in read(k, "train") if norm(t) not in held]


def off_topic(count: int) -> list[Request]:
    rows = [e.text for e in load_clinc150(CLINC).train if e.intent not in OVERLAP]
    return [Request(t, None) for t in random.Random(SEED).sample(rows, count)]


def fresh() -> list[dict[str, Any]]:
    used = {norm(i["text"]) for i in load("test", 30)[0]}
    return [
        {"intent": k, "text": t, "gold": {s.field: t[s.start:s.end] for s in spans}}
        for k in FIELDS for t, spans in read(k, "validate") if norm(t) not in used
    ]


def clinc_off_topic(key: str) -> list[str]:
    return [text for text, _ in json.loads(CLINC.read_text())[key]]


def make(option: tuple[float, int, float], requests: Sequence[Request]) -> RequestReader:
    alpha, count, limit = option
    return RequestReader(alpha=alpha, min_confidence=limit).fit([*requests, *off_topic(count)])


def rows_of(items: Sequence[dict[str, Any]], run: Callable[[str], tuple[str | None, dict[str, str]]]) -> list[dict[str, Any]]:
    """Fields under a wrong kind keep counting as found, under names that match nothing."""
    rows = []
    for item in items:
        start = time.perf_counter()
        kind, found = run(item["text"])
        seconds = time.perf_counter() - start
        if kind != item["intent"]:
            found = {f"{kind}.{name}": value for name, value in found.items()}
        rows.append({**item, "kind": kind, "found": found, "output_tokens": 0, "seconds": seconds})
    return rows


def score(rows: Sequence[dict[str, Any]], refusals: Sequence[bool]) -> dict[str, Any]:
    whole = summarise(rows)
    return {
        "f1": whole["f1"], "precision": whole["precision"], "recall": whole["recall"], "requests": len(rows),
        "kind_right": sum(r["kind"] == r["intent"] for r in rows), "real_refused": sum(r["kind"] is None for r in rows),
        "all_right": sum(r["kind"] == r["intent"] and {k: clean(v) for k, v in r["found"].items()} == {k: clean(v) for k, v in r["gold"].items()} for r in rows),
        "off_topic": len(refusals), "off_topic_refused": sum(refusals), "median_seconds": whole["median_seconds"],
        "slowest_1_percent_seconds": statistics.quantiles([r["seconds"] for r in rows], n=100)[98],
    }


def report(name: str, summary: dict[str, Any]) -> None:
    print(name, json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in summary.items()}), flush=True)


def save(name: str, body: dict[str, Any], out: Path) -> None:
    path = out / f"pipeline_benchmark-{name}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    path.write_text(json.dumps({"experiment": "pipeline_benchmark", "name": name, "commit": git_commit(), "seed": SEED, "runtime": asdict(runtime_info()), **body}, indent=2))
    print(path)


def small(split: str, out: Path) -> None:
    requests = training()
    if split == "dev":
        rng, held = random.Random(SEED), set()
        for kind in FIELDS:
            held |= set(rng.sample([i for i, r in enumerate(requests) if r.kind == kind], 100))
        items = [{"intent": r.kind, "text": r.text, "gold": {s.field: r.text[s.start:s.end] for s in r.spans}} for i, r in enumerate(requests) if i in held]
        texts = {norm(i["text"]) for i in items}
        requests = [r for r in requests if norm(r.text) not in texts]
        off = clinc_off_topic("oos_train") + clinc_off_topic("oos_val")
        for option in OPTIONS:
            if option[2] == LIMITS[0]:
                reader = make(option, requests)
            reader.min_confidence = option[2]
            report(f"dev {option}", score(rows_of(items, lambda t: ((r := reader.read(t)).kind, r.fields)), [reader.read(t).kind is None for t in off]))
        return
    items, off = fresh(), clinc_off_topic("oos_test")
    start = time.perf_counter()
    reader = make(CHOSEN, requests)
    trained = time.perf_counter() - start
    rows = rows_of(items, lambda t: ((r := reader.read(t)).kind, r.fields))
    refused = [t for t in off if reader.read(t).kind is None]
    summary = score(rows, [t in set(refused) for t in off])
    report("reader", summary)
    told = [{**i, "kind": i["intent"], "found": reader.fields(i["text"], i["intent"]), "output_tokens": 0, "seconds": 0.0} for i in items]
    report("taggers told the kind", {k: v for k, v in summarise(told).items() if k in ("f1", "precision", "recall", "requests_all_right")})
    single = SpanTagger().fit([(r.text, r.spans) for r in requests])

    def alone(text: str) -> dict[str, str]:
        found: dict[str, str] = {}
        for span in single.predict(text):
            found.setdefault(span.field, text[span.start:span.end])
        return found
    joint = [{**i, "found": alone(i["text"]), "output_tokens": 0, "seconds": 0.0} for i in items]
    report("one tagger for all kinds", {k: v for k, v in summarise(joint).items() if k in ("f1", "precision", "recall", "requests_all_right")})
    model = out / "reader-snips.json"
    reader.save(model)
    code = ("import sys,time;a=time.perf_counter();from pathlib import Path;from tinyai.reader import RequestReader;from tinyai.metrics import peak_rss_bytes;"
            "r=RequestReader.load(Path(sys.argv[1]));r.read('weather in Leeds');print(time.perf_counter()-a,peak_rss_bytes())")
    load_seconds, rss = map(float, subprocess.run([sys.executable, "-c", code, str(model)], capture_output=True, text=True, check=True).stdout.split())
    use = {"training_seconds": trained, "training_requests": len(requests), "off_topic_examples": CHOSEN[1], "parameters": reader.parameters,
           "file_bytes": model.stat().st_size, "start_seconds": load_seconds, "peak_rss_bytes": rss}
    print(use)
    save("reader", {"summary": summary, "told_kind": summarise(told), "one_tagger": summarise(joint), "use": use, "rows": rows,
                    "off_topic_accepted": [{"text": t, **asdict(reader.read(t))} for t in off if t not in set(refused)]}, out)


def large(path: Path, out: Path) -> None:
    from llama_cpp import Llama
    llm = Llama(str(path), n_ctx=8192, n_threads=2, seed=SEED, verbose=False)
    rng = random.Random(SEED)
    items = [i for k in FIELDS for i in rng.sample([x for x in fresh() if x["intent"] == k], 10)]
    off = rng.sample(clinc_off_topic("oos_test"), 30)
    names = {k: what for k, (what, _) in FIELDS.items()}
    prompt = (
        "Say what kind of request the text is and extract its fields. Reply with one JSON object and nothing else, with the key \"kind\" "
        "and one key per field that the request mentions. Copy each value exactly as it is written in the request. Leave out every field "
        "that the request does not mention. If it is none of these kinds, reply {\"kind\": \"other\"}.\n"
        + "\n".join(f"{what}: {', '.join(n for n, _ in fields.values())}" for what, fields in FIELDS.values())
    )
    shots = [(t, {"kind": names[k], **{FIELDS[k][1][s.field][0]: t[s.start:s.end] for s in spans}}) for k, rows in few_examples(10).items() for t, spans in rows]
    shots += [(r.text, {"kind": "other"}) for r in off_topic(10)]
    rng.shuffle(shots)
    turns = [{"role": "system", "content": prompt}]
    for text, reply in shots:
        turns += [{"role": "user", "content": text.strip()}, {"role": "assistant", "content": json.dumps(reply, ensure_ascii=False)}]

    def ask(text: str) -> tuple[str | None, dict[str, str]]:
        reply = llm.create_chat_completion([*turns, {"role": "user", "content": text.strip()}], temperature=0.0, max_tokens=256)["choices"][0]["message"]["content"] or ""
        try:
            answer = json.loads(reply[reply.index("{"): reply.rindex("}") + 1])
        except ValueError:
            return "unreadable", {}
        kind = next((k for k, what in names.items() if what == answer.get("kind")), None if answer.get("kind") == "other" else "unknown")
        if kind not in FIELDS:
            return kind, {}
        found = {slot: str(answer[n]) for slot, (n, _) in FIELDS[kind][1].items() if answer.get(n) is not None}
        return kind, {k: v for k, v in found.items() if clean(v) not in BLANK and clean(v) in clean(text)}
    ask("will it rain in Paris")  # reads the long prompt once
    rows = rows_of(items, ask)
    refused = [ask(t)[0] is None for t in off]
    summary = score(rows, refused)
    report("7B, checked", summary)
    reader = make(CHOSEN, training())
    same = score(rows_of(items, lambda t: ((r := reader.read(t)).kind, r.fields)), [reader.read(t).kind is None for t in off])
    report("reader on the same requests", same)
    save("qwen2.5-7b", {"summary": summary, "reader_same_requests": same, "model_sha256": file_sha256(path), "peak_rss_bytes": peak_rss_bytes(),
                        "rows": rows, "off_topic": list(zip(off, refused))}, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--model", type=Path, help="GGUF file: run the large model on the test requests instead")
    args = parser.parse_args()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    large(args.model, out) if args.model else small(args.split, out)


if __name__ == "__main__":
    main()
