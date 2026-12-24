"""Step 7b (experimental): does a language model catch up when it sees labelled examples?

The 7B llm of step 7 gets worked examples of the same kind of request as earlier
turns of the chat. The same 210 test requests, fields and scoring are used. The
tagger is also trained on exactly the examples in the prompt.

The number of examples was chosen on 35 development requests and then fixed in
CHOSEN. Fixed before any test request was run with examples:

  Primary: F1 of the llm with examples minus the tagger trained on all labels,
  both checked against the text, 95% interval from paired resamples.
  Rule: the llm has caught up if it is less than 5 points behind.
  Secondary: against the same llm without examples (step 7), and against the
  tagger trained on the same few examples.

The test requests were already used once in step 7, so they are not fresh. No
choice here was made on them.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time
from typing import Any

from comprehension_benchmark import ROOT, file_sha256
from extract_benchmark import BLANK, FIELDS, LLM_PROMPT, MISSING, SEED, checked, clean, load, make_tagger, read, summarise
from tinyai.metrics import git_commit, peak_rss_bytes, runtime_info

COUNTS = (10, 20)
CHOSEN = 10  # development F1 0.876 with 10 examples, 0.855 with 20


def examples(count: int) -> dict[str, list[Any]]:
    """The first ``count`` of a fixed shuffle, without any development or validation text."""
    held = {i["text"].strip().lower() for i in load("dev", 30)[0]}
    picked = {}
    for number, intent in enumerate(FIELDS):
        held |= {text.strip().lower() for text, _ in read(intent, "validate")}
        rows = [e for e in read(intent, "train") if e[0].strip().lower() not in held]
        picked[intent] = random.Random(SEED + number).sample(rows, len(rows))[:count]
    return picked


def answer(intent: str, text: str, spans: Any) -> str:
    found = {s.field: text[s.start:s.end] for s in spans}
    return json.dumps({name: found[slot] for slot, (name, _) in FIELDS[intent][1].items() if slot in found}, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    from llama_cpp import Llama
    llm = Llama(str(args.model), n_ctx=4096, n_threads=2, seed=SEED, verbose=False)
    items, _ = load(args.split, 30)
    if args.split == "dev":
        items = items[::2]
    for count in COUNTS if args.split == "dev" else (CHOSEN,):
        shots = examples(count)
        name = f"{args.model.stem}-{count}-examples"
        partial = args.out / f"fewshot-{args.split}-{name}.partial.json"
        rows = json.loads(partial.read_text()) if partial.exists() else []
        for item in items[len(rows):]:
            intent, text = item["intent"], item["text"]
            what, fields = FIELDS[intent]
            prompt = LLM_PROMPT.format(what=what, missing=MISSING["leave out"], fields="\n".join(f"- {n}: {d}" for n, d in fields.values()))
            messages = [{"role": "system", "content": prompt}]
            for shot, spans in shots[intent]:
                messages += [{"role": "user", "content": shot.strip()}, {"role": "assistant", "content": answer(intent, shot, spans)}]
            start = time.perf_counter()
            done = llm.create_chat_completion([*messages, {"role": "user", "content": text.strip()}], temperature=0.0, max_tokens=256)
            seconds = time.perf_counter() - start
            reply = done["choices"][0]["message"]["content"] or ""
            try:
                values = json.loads(reply[reply.index("{"): reply.rindex("}") + 1])
            except ValueError:
                values = {}
            found = {slot: str(values[n]) for slot, (n, _) in fields.items() if values.get(n) is not None and clean(str(values[n])) not in BLANK}
            rows.append({**item, "found": found, "output_tokens": done["usage"]["completion_tokens"], "prompt_tokens": done["usage"]["prompt_tokens"], "seconds": seconds})
            partial.parent.mkdir(parents=True, exist_ok=True)
            partial.write_text(json.dumps(rows))
        tag, _ = make_tagger(shots, "8 epochs")
        same = [{**i, "found": tag(i["intent"], i["text"])[0], "output_tokens": 0, "seconds": 0.0} for i in items]
        for label, found_rows in ((name, rows), (name + " (checked)", checked(rows)), (f"tagger on the same {count}", same)):
            print(args.split, label, json.dumps({k: round(v, 4) for k, v in summarise(found_rows).items()}), flush=True)
        if args.split == "test":
            stamp = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
            shared = {"experiment": "fewshot_benchmark", "seed": SEED, "commit": git_commit(), "runtime": asdict(runtime_info()), "examples_per_intent": count}
            for label, found_rows, extra in ((name, rows, {"model_sha256": file_sha256(args.model), "peak_rss_bytes": peak_rss_bytes()}), (f"tagger-{count}-examples", same, {})):
                path = args.out / f"fewshot_benchmark-{label}-{stamp}.json"
                path.write_text(json.dumps({"name": label, **shared, **extra, "summary": summarise(found_rows), "rows": found_rows}, indent=2))
                print(path)


if __name__ == "__main__":
    main()
