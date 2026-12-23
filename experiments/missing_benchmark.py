"""Step 5e (experimental): does naming the gaps fix the table's weak spot?

Step 5d suggested that a 7B model reads presence worse from a table with empty
cells. This repeats the question on new records, and adds a table whose gaps say
"none". Fixed before any model output was seen:

  Primary, 7B model, "missing" questions only, exact McNemar, Holm over the two:
    H1  empty-cell table is worse than compact JSON     (replicates 5d)
    H2  the "none" table is better than the empty-cell table
  Everything else, including the 1.5B model, is secondary.

Decision rule for the tool built on this: a table is the default only if its
variant is not behind compact JSON by 5 points or more on "missing".
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time
from typing import Any, Callable, Sequence

from comprehension_benchmark import ROOT, file_sha256, is_correct, make_records, mcnemar
from tinyai import load_clinc150
from tinyai.compact import encode_table
from tinyai.metrics import git_commit, peak_rss_bytes, runtime_info

SEED = 20251223  # 5d used 20250922
BASE = "You answer questions about data records. Reply with the answer only, no explanation. "
TABLE = "Data is a tab-separated table whose first line names the columns. {} means that the record does not have that field."
FORMATS: dict[str, tuple[str, Callable[[Any], str]]] = {
    "json_indented": ("Data is JSON.", lambda r: json.dumps(r, indent=2, ensure_ascii=False)),
    "json_compact": ("Data is JSON.", lambda r: json.dumps(r, separators=(",", ":"), ensure_ascii=False)),
    "table": (TABLE.format("An empty cell"), lambda r: encode_table(r) or ""),
    "table_none": (TABLE.format("The word none"), lambda r: encode_table(r, "none") or ""),
}


def make_questions(records: Sequence[dict[str, Any]], rng: random.Random) -> list[dict[str, str]]:
    """Twelve "missing" (six yes, six no, no repeats), three lookup, three reverse."""
    questions = []
    pairs = [(r, f) for r in records for f in ("refund", "agent")]
    for present, answer in ((True, "yes"), (False, "no")):
        for record, field in rng.sample([p for p in pairs if (p[1] in p[0]) == present], 6):
            questions.append({"kind": "missing", "answer": answer, "text": f"Does the record with id {record['id']} have a value for {field}? Answer yes or no."})
    for record in rng.sample(list(records), 3):
        field = rng.choice(["channel", "priority", "city"])
        questions.append({"kind": "lookup", "answer": str(record[field]), "text": f"What is the {field} of the record with id {record['id']}?"})
    for record in rng.sample(list(records), 3):
        questions.append({"kind": "reverse", "answer": str(record["id"]), "text": f"What is the id of the record whose message is \"{record['message']}\"?"})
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
    saved = args.out / f"{args.model.stem}-missing-{args.payloads}.partial.json" if args.model else None
    rows = json.loads(saved.read_text()) if saved and saved.exists() else []
    finished = {r["payload"] for r in rows}
    for payload in range(args.payloads):
        records = make_records(texts, 20, rng)
        questions = make_questions(records, rng)
        if payload in finished:
            continue
        for name, (note, render) in FORMATS.items():
            data = render(records)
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
                rows.append({
                    "payload": payload, "question": number, "format": name, **question, "reply": reply,
                    "prompt_tokens": used, "correct": is_correct(reply, question["answer"]),
                    "seconds": time.perf_counter() - start,
                })
        if saved:
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_text(json.dumps(rows))
        print(f"payload {payload + 1}/{args.payloads}", flush=True)

    def outcome(name: str, *kinds: str) -> list[bool]:
        return [r["correct"] for r in rows if r["format"] == name and (not kinds or r["kind"] in kinds)]

    summary = {}
    for name in FORMATS:
        some = [r for r in rows if r["format"] == name]
        yes = [r["correct"] for r in some if r["kind"] == "missing" and r["answer"] == "yes"]
        summary[name] = {
            **{k: f"{sum(outcome(name, k))}/{len(outcome(name, k))}" for k in ("missing", "lookup", "reverse")},
            "missing_yes": f"{sum(yes)}/{len(yes)}",
            "mean_prompt_tokens": sum(r["prompt_tokens"] for r in some) / len(some),
        }
        print(name, summary[name])
    tests = {
        "H1 table vs json_compact": mcnemar(outcome("json_compact", "missing"), outcome("table", "missing")),
        "H2 table_none vs table": mcnemar(outcome("table", "missing"), outcome("table_none", "missing")),
        "table_none vs json_compact": mcnemar(outcome("json_compact", "missing"), outcome("table_none", "missing")),
    }
    print(tests)
    if llm:
        record = {
            "experiment": "missing_benchmark", "commit": git_commit(), "runtime": asdict(runtime_info()),
            "model": args.model.name, "model_sha256": file_sha256(args.model), "seed": SEED,
            "summary": summary, "p_values_unadjusted": tests, "rows": rows, "peak_rss_bytes": peak_rss_bytes(),
        }
        path = args.out / f"missing_benchmark-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
        path.write_text(json.dumps(record, indent=2))
        print(path)


if __name__ == "__main__":
    main()
