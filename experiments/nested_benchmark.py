"""Step 6b (experimental): can a local model read nested fields as dotted columns?

Each record holds two nested objects, ``customer`` and ``agent``, that share the
field names ``name``, ``city`` and ``team``, so an answer from the wrong object is
a visible error. Fixed before any model output was seen:

  Primary, 7B model, "nested" questions only, exact McNemar, Holm over the two:
    H1  dotted columns differ from the table with nested JSON in its cells
    H2  dotted columns differ from compact JSON
  Everything else, including the 1.5B model, is secondary.

Decision rule: ``encode`` may choose dotted columns by itself only if, on the
7B model's "nested" questions, they are less than 5 points behind both the
table with JSON cells and compact JSON.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Sequence

from comprehension_benchmark import ROOT, file_sha256, is_correct, mcnemar
from tinyai import load_clinc150
from tinyai.compact import decode, encode_table, same_value
from tinyai.metrics import git_commit, peak_rss_bytes, runtime_info

SEED = 20251224  # 5d used 20250922, 5e used 20251223
BASE = "You answer questions about data records. Reply with the answer only, no explanation. "
TABLE = "Data is a tab-separated table whose first line names the columns. An empty cell means that the record does not have that field."
FORMATS: dict[str, tuple[str, Callable[[Any], str]]] = {
    "json_indented": ("Data is JSON.", lambda r: json.dumps(r, indent=2, ensure_ascii=False)),
    "json_compact": ("Data is JSON.", lambda r: json.dumps(r, separators=(",", ":"), ensure_ascii=False)),
    "table_cells": (TABLE + " Some cells hold JSON.", lambda r: encode_table(r) or ""),
    "table_dotted": (TABLE + " A column named a.b is the field b of a.", lambda r: encode_table(r, dotted=True) or ""),
}
NAMES = ["Ana", "Ben", "Cleo", "Dev", "Ewa", "Finn", "Gita", "Hugo"]
CITIES = ["Leeds", "York", "Bath", "Derby", "Truro", "Wells"]
TEAMS = ["red", "blue", "green", "amber"]


def make_records(texts: Sequence[str], count: int, rng: random.Random) -> list[dict[str, Any]]:
    """The two people on a record never share a value, so the wrong one is never right."""
    records = []
    for number, text in zip(rng.sample(range(1000, 9999), count), rng.sample(list(texts), count)):
        people = [
            {"name": name, "city": city, "team": team}
            for name, city, team in zip(rng.sample(NAMES, 2), rng.sample(CITIES, 2), rng.sample(TEAMS, 2))
        ]
        if rng.random() < 0.5:
            people[0]["phone"] = str(rng.randint(100000, 999999))
        records.append({"id": number, "message": text, "customer": people[0], "agent": people[1], "priority": rng.randint(1, 9)})
    return records


def make_questions(records: Sequence[dict[str, Any]], rng: random.Random) -> list[dict[str, str]]:
    """Twelve nested lookups (six per object), three flat lookups, three presence questions."""
    questions = []
    for person in ("customer", "agent"):
        for record in rng.sample(list(records), 6):
            field = rng.choice(["name", "city", "team"])
            other = record["agent" if person == "customer" else "customer"][field]
            questions.append({"kind": "nested", "answer": record[person][field], "wrong_object": other, "text": f"What is the {field} of the {person} on the record with id {record['id']}?"})
    for record in rng.sample(list(records), 3):
        questions.append({"kind": "flat", "answer": str(record["priority"]), "wrong_object": "", "text": f"What is the priority of the record with id {record['id']}?"})
    for record in rng.sample(list(records), 3):
        answer = "yes" if "phone" in record["customer"] else "no"
        questions.append({"kind": "missing", "answer": answer, "wrong_object": "", "text": f"Does the customer on the record with id {record['id']} have a phone? Answer yes or no."})
    return questions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, help="GGUF file; omit to check the harness with a perfect answerer")
    parser.add_argument("--payloads", type=int, default=10)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    llm = None
    if args.model:
        from llama_cpp import Llama
        llm = Llama(str(args.model), n_ctx=8192, n_threads=2, seed=SEED, verbose=False)

    texts = [e.text for e in load_clinc150(ROOT / "data" / "clinc150" / "data_full.json").test]
    rng = random.Random(SEED)
    saved = args.out / f"{args.model.stem}-nested-{args.payloads}.partial.json" if args.model else None
    rows = json.loads(saved.read_text()) if saved and saved.exists() else []
    finished = {r["payload"] for r in rows}
    for payload in range(args.payloads):
        records = make_records(texts, 20, rng)
        questions = make_questions(records, rng)
        if payload in finished:
            continue
        for name, (note, render) in FORMATS.items():
            data = render(records)
            assert same_value(decode(data), records)
            for number, question in enumerate(questions):
                start = time.perf_counter()
                reply, used = question["answer"], 0
                if llm:
                    done = llm.create_chat_completion(
                        [{"role": "system", "content": BASE + note},
                         {"role": "user", "content": f"{data}\n\n{question['text']}"}],
                        temperature=0.0, max_tokens=24,
                    )
                    reply, used = done["choices"][0]["message"]["content"] or "", done["usage"]["prompt_tokens"]
                correct = is_correct(reply, question["answer"])
                rows.append({
                    "payload": payload, "question": number, "format": name, **question, "reply": reply,
                    "prompt_tokens": used, "correct": correct,
                    "from_wrong_object": not correct and bool(re.search(r"\w", question["wrong_object"])) and is_correct(reply, question["wrong_object"]),
                    "seconds": time.perf_counter() - start,
                })
        if saved:
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_text(json.dumps(rows))
        print(f"payload {payload + 1}/{args.payloads}", flush=True)

    def outcome(name: str, kind: str) -> list[bool]:
        return [r["correct"] for r in rows if r["format"] == name and r["kind"] == kind]

    summary = {}
    for name in FORMATS:
        some = [r for r in rows if r["format"] == name]
        summary[name] = {
            **{k: f"{sum(outcome(name, k))}/{len(outcome(name, k))}" for k in ("nested", "flat", "missing")},
            "from_wrong_object": sum(r["from_wrong_object"] for r in some),
            "mean_prompt_tokens": sum(r["prompt_tokens"] for r in some) / len(some),
            "seconds": sum(r["seconds"] for r in some),
        }
        print(name, summary[name])
    dotted = outcome("table_dotted", "nested")
    tests = {
        f"table_dotted vs {name}": mcnemar(outcome(name, "nested"), dotted)
        for name in ("table_cells", "json_compact", "json_indented")
    }
    print(tests)
    if llm:
        record = {
            "experiment": "nested_benchmark", "commit": git_commit(), "runtime": asdict(runtime_info()),
            "model": args.model.name, "model_sha256": file_sha256(args.model), "seed": SEED,
            "summary": summary, "p_values_unadjusted": tests, "rows": rows, "peak_rss_bytes": peak_rss_bytes(),
        }
        path = args.out / f"nested_benchmark-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
        path.write_text(json.dumps(record, indent=2))
        print(path)


if __name__ == "__main__":
    main()
