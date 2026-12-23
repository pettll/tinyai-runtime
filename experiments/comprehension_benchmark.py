"""Step 5d (experimental): does a local model read the table form as well as JSON?

The same records and questions are shown to one model in three formats
(indented JSON, compact JSON, tinyai.compact table). Greedy decoding, exact
match after normalisation. Pairing by question removes question difficulty, and
the exact McNemar test compares each compact format with indented JSON.

Question kinds: lookup (field of a given id), reverse (id of a given message),
missing (is an optional field present on a record; half yes, half no).
Everything is fixed before any model output is seen. Nothing is tuned.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from math import comb
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Sequence

from tinyai import load_clinc150
from tinyai.compact import encode_table
from tinyai.metrics import git_commit, peak_rss_bytes, runtime_info

ROOT = Path(__file__).resolve().parents[1]
SEED = 20250922
FORMATS: dict[str, Callable[[Any], str]] = {
    "json_indented": lambda r: json.dumps(r, indent=2, ensure_ascii=False),
    "json_compact": lambda r: json.dumps(r, separators=(",", ":"), ensure_ascii=False),
    "table": lambda r: encode_table(r) or "",
}
SYSTEM = (
    "You answer questions about data records. Reply with the answer only, no explanation. "
    "Data is JSON, or a tab-separated table whose first line names the columns and whose "
    "empty cells mean that the record does not have that field."
)


def make_records(texts: Sequence[str], count: int, rng: random.Random) -> list[dict[str, Any]]:
    records = []
    for number, text in zip(rng.sample(range(1000, 9999), count), rng.sample(list(texts), count)):
        record: dict[str, Any] = {
            "id": number, "channel": rng.choice(["chat", "email", "phone"]),
            "priority": rng.randint(1, 9), "message": text,
            "city": rng.choice(["Leeds", "York", "Bath", "Derby", "Truro", "Wells"]),
        }
        if rng.random() < 0.5:
            record["refund"] = rng.randint(10, 99)
        if rng.random() < 0.5:
            record["agent"] = rng.choice(["Ana", "Ben", "Cleo", "Dev"])
        records.append(record)
    return records


def make_questions(records: Sequence[dict[str, Any]], per_kind: int, rng: random.Random) -> list[dict[str, str]]:
    questions = []
    for record in rng.sample(list(records), per_kind):
        field = rng.choice(["channel", "priority", "city"])
        questions.append({"kind": "lookup", "text": f"What is the {field} of the record with id {record['id']}?", "answer": str(record[field])})
    for record in rng.sample(list(records), per_kind):
        questions.append({"kind": "reverse", "text": f"What is the id of the record whose message is \"{record['message']}\"?", "answer": str(record["id"])})
    for index in range(per_kind):
        field = rng.choice(["refund", "agent"])
        pool = [r for r in records if (field in r) == (index % 2 == 0)] or list(records)
        record = rng.choice(pool)
        questions.append({"kind": "missing", "text": f"Does the record with id {record['id']} have a value for {field}? Answer yes or no.", "answer": "yes" if field in record else "no"})
    return questions


def file_sha256(path: Path) -> str:
    """Read in pieces: a model file can be larger than the free memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def is_correct(reply: str, answer: str) -> bool:
    """The first line, or its last word, equals the answer (case and punctuation ignored)."""
    line = reply.strip().splitlines()[0] if reply.strip() else ""
    words = re.findall(r"[a-z0-9]+", line.lower())
    return bool(words) and answer.lower() in (words[0], words[-1])


def mcnemar(first: Sequence[bool], second: Sequence[bool]) -> float:
    """Exact two-sided McNemar p-value for paired outcomes."""
    only_first = sum(a and not b for a, b in zip(first, second, strict=True))
    only_second = sum(b and not a for a, b in zip(first, second, strict=True))
    n = only_first + only_second
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(only_first, only_second) + 1)) / 2**n)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, help="GGUF file; omit to check the harness with a perfect answerer")
    parser.add_argument("--payloads", type=int, default=10)
    parser.add_argument("--records", type=int, default=20)
    parser.add_argument("--per-kind", type=int, default=6)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    llm = None
    if args.model:
        from llama_cpp import Llama
        llm = Llama(str(args.model), n_ctx=8192, n_threads=args.threads, seed=SEED, verbose=False)

    texts = [e.text for e in load_clinc150(ROOT / "data" / "clinc150" / "data_full.json").test]
    rng = random.Random(SEED)
    # Finished payloads are saved, so a stopped run carries on where it was.
    saved = args.out / f"{args.model.stem}-{args.payloads}x{args.records}x{args.per_kind}.partial.json" if args.model else None
    rows = json.loads(saved.read_text()) if saved and saved.exists() else []
    finished = {r["payload"] for r in rows}
    for payload in range(args.payloads):
        records = make_records(texts, args.records, rng)
        questions = make_questions(records, args.per_kind, rng)
        if payload in finished:
            continue
        for name, render in FORMATS.items():
            data = render(records)
            for number, question in enumerate(questions):
                start = time.perf_counter()
                reply, used = question["answer"], 0
                if llm:
                    done = llm.create_chat_completion(
                        [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"{data}\n\n{question['text']}"}],
                        temperature=0.0, max_tokens=24,
                    )
                    reply, used = done["choices"][0]["message"]["content"] or "", done["usage"]["prompt_tokens"]
                rows.append({
                    "payload": payload, "question": number, "kind": question["kind"], "format": name,
                    "answer": question["answer"], "reply": reply, "prompt_tokens": used,
                    "correct": is_correct(reply, question["answer"]), "seconds": time.perf_counter() - start,
                })
        if saved:
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_text(json.dumps(rows))
        print(f"payload {payload + 1}/{args.payloads}", flush=True)

    outcome = {name: [r["correct"] for r in rows if r["format"] == name] for name in FORMATS}
    summary = {}
    for name in FORMATS:
        some = [r for r in rows if r["format"] == name]
        kinds = {k: [r["correct"] for r in some if r["kind"] == k] for k in ("lookup", "reverse", "missing")}
        summary[name] = {
            "questions": len(some), "accuracy": sum(outcome[name]) / len(some),
            **{k: sum(v) / len(v) for k, v in kinds.items()},
            "mean_prompt_tokens": sum(r["prompt_tokens"] for r in some) / len(some),
            "p_against_json_indented": mcnemar(outcome["json_indented"], outcome[name]),
        }
        print(name, summary[name])
    if llm:
        record = {
            "experiment": "comprehension_benchmark", "commit": git_commit(), "runtime": asdict(runtime_info()),
            "model": args.model.name, "model_sha256": file_sha256(args.model),
            "seed": SEED, "summary": summary, "rows": rows, "peak_rss_bytes": peak_rss_bytes(),
        }
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / f"comprehension_benchmark-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
        path.write_text(json.dumps(record, indent=2))
        print(path)


if __name__ == "__main__":
    main()
