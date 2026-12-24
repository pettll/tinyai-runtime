"""Step 7e (experimental): small predictors first, a large model only when unsure.

``tinyai.reader`` answers a request unless it refuses it or its tagger is unsure
(``SpanTagger.margin`` below a cut-off). Those go to Qwen2.5 7B:

  refused  the 7B names the kind, or says other, from the prompt of step 7c;
           if it names one, it extracts the fields with the prompt of step 7b
  unsure   the reader's kind is kept and the 7B extracts the fields (step 7b)

Values that are not in the text are dropped. Requests: the 487 real ones of step
7c and 100 of its 1,000 off-topic ones, drawn before any was handed over. They
are not fresh, but no choice was made on them: the cut-offs are the margins of the
5, 10 and 20% least sure of 689 practice requests, where the last held 57 of the
85 wrong readings. The prompts are those of the earlier steps, unchanged.

Rule, fixed before the 7B read any of these requests. At the 20% cut-off:
  1. field F1 on real requests is at least 1 point above the reader alone;
  2. at most 2% of real requests end up refused;
  3. at least 90% of off-topic requests are refused;
  4. at most 25% of real requests are handed over.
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
from extract_benchmark import BLANK, FIELDS, LLM_PROMPT, MISSING, SEED, clean, interval, summarise
from fewshot_benchmark import answer, examples as few_examples
from pipeline_benchmark import CHOSEN, clinc_off_topic, fresh, make, off_topic, training
from tinyai.metrics import git_commit, peak_rss_bytes, runtime_info

CUTS = {"refused only": 0.0, "least sure 5%": 1.733, "least sure 10%": 3.271, "least sure 20%": 6.426}


def parse(reply: str) -> dict[str, Any]:
    try:
        found = json.loads(reply[reply.index("{"): reply.rindex("}") + 1])
    except ValueError:
        return {}
    return found if isinstance(found, dict) else {}


class Large:
    def __init__(self, path: Path) -> None:
        from llama_cpp import Llama
        self.llm = Llama(str(path), n_ctx=8192, n_threads=2, seed=SEED, verbose=False)
        self.shots = few_examples(10)
        self.names = {k: what for k, (what, _) in FIELDS.items()}
        prompt = (
            "Say what kind of request the text is and extract its fields. Reply with one JSON object and nothing else, with the key \"kind\" "
            "and one key per field that the request mentions. Copy each value exactly as it is written in the request. Leave out every field "
            "that the request does not mention. If it is none of these kinds, reply {\"kind\": \"other\"}.\n"
            + "\n".join(f"{what}: {', '.join(n for n, _ in fields.values())}" for what, fields in FIELDS.values())
        )
        shots = [(t, {"kind": self.names[k], **{FIELDS[k][1][s.field][0]: t[s.start:s.end] for s in spans}}) for k, rows in self.shots.items() for t, spans in rows]
        shots += [(r.text, {"kind": "other"}) for r in off_topic(10)]
        random.Random(SEED).shuffle(shots)
        self.kind_turns = self.turns(prompt, [(t, json.dumps(a, ensure_ascii=False)) for t, a in shots])

    @staticmethod
    def turns(prompt: str, shots: list[tuple[str, str]]) -> list[dict[str, str]]:
        found = [{"role": "system", "content": prompt}]
        for text, reply in shots:
            found += [{"role": "user", "content": text.strip()}, {"role": "assistant", "content": reply}]
        return found

    def ask(self, turns: list[dict[str, str]], text: str) -> dict[str, Any]:
        done = self.llm.create_chat_completion([*turns, {"role": "user", "content": text.strip()}], temperature=0.0, max_tokens=256)
        return parse(done["choices"][0]["message"]["content"] or "")

    def kind(self, text: str) -> str | None:
        said = self.ask(self.kind_turns, text).get("kind")
        return next((k for k, what in self.names.items() if what == said), None)

    def fields(self, text: str, kind: str) -> dict[str, str]:
        what, fields = FIELDS[kind]
        prompt = LLM_PROMPT.format(what=what, missing=MISSING["leave out"], fields="\n".join(f"- {n}: {d}" for n, d in fields.values()))
        said = self.ask(self.turns(prompt, [(t, answer(kind, t, s)) for t, s in self.shots[kind]]), text)
        found = {slot: str(said[n]) for slot, (n, _) in fields.items() if said.get(n) is not None}
        return {k: v for k, v in found.items() if clean(v) not in BLANK and clean(v) in clean(text)}


def scored(row: dict[str, Any], kind: str | None, fields: dict[str, str], seconds: float) -> dict[str, Any]:
    named = fields if kind == row["intent"] else {f"{kind}.{k}": v for k, v in fields.items()}
    return {**row, "kind": kind, "found": named, "seconds": seconds, "output_tokens": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    reader = make(CHOSEN, training())
    items = fresh() + [{"intent": None, "text": t, "gold": {}} for t in random.Random(SEED + 1).sample(clinc_off_topic("oos_test"), 100)]
    for item in items:
        first = reader.read(item["text"])
        item["reader"] = asdict(first)
        item["margin"] = reader._taggers[first.kind].margin(item["text"]) if first.kind else None

    saved = args.out / "handover.partial.json"
    done: dict[str, Any] = json.loads(saved.read_text()) if saved.exists() else {}
    large = Large(args.model)
    top = max(CUTS.values())

    def run(key: str, work: Any) -> None:
        if key not in done:
            start = time.perf_counter()
            value = work()
            done[key] = {"value": value, "seconds": time.perf_counter() - start}
            saved.write_text(json.dumps(done))

    refused = [i for i in items if i["reader"]["kind"] is None]
    for number, item in enumerate(refused):
        run("kind|" + item["text"], lambda: large.kind(item["text"]))
        if number % 20 == 19:
            print(f"kinds {number + 1}/{len(refused)}", flush=True)
    work = [(i, done["kind|" + i["text"]]["value"]) for i in refused] + [(i, i["reader"]["kind"]) for i in items if i["margin"] is not None and i["margin"] < top]
    work = sorted((w for w in work if w[1]), key=lambda w: w[1])  # one kind at a time, so its prompt is read once
    for number, (item, kind) in enumerate(work):
        run(f"{kind}|" + item["text"], lambda: large.fields(item["text"], kind))
        if number % 20 == 19:
            print(f"fields {number + 1}/{len(work)}", flush=True)

    def result(cut: float | None) -> tuple[list[dict[str, Any]], int]:
        rows, passed = [], 0
        for item in items:
            row = {k: item[k] for k in ("intent", "text", "gold")}
            kind, fields, seconds = item["reader"]["kind"], item["reader"]["fields"], 0.0004
            if cut is not None and kind is None:
                asked = done["kind|" + item["text"]]
                kind, seconds, passed = asked["value"], asked["seconds"], passed + (item["intent"] is not None)
                if kind:
                    fields = done[f"{kind}|" + item["text"]]["value"]
                    seconds += done[f"{kind}|" + item["text"]]["seconds"]
            elif cut is not None and item["margin"] < cut:
                asked = done[f"{kind}|" + item["text"]]
                fields, seconds, passed = asked["value"], asked["seconds"], passed + (item["intent"] is not None)
            rows.append(scored(row, kind, fields, seconds))
        return rows, passed

    summaries, all_rows = {}, {}
    for name, cut in {"reader alone": None, **CUTS}.items():
        rows, passed = result(cut)
        real, off = [r for r in rows if r["intent"]], [r for r in rows if not r["intent"]]
        whole = summarise(real)
        summaries[name] = {
            "f1": whole["f1"], "precision": whole["precision"], "recall": whole["recall"],
            "all_right": sum({k: clean(v) for k, v in r["found"].items()} == {k: clean(v) for k, v in r["gold"].items()} and r["kind"] == r["intent"] for r in real),
            "kind_right": sum(r["kind"] == r["intent"] for r in real), "real_refused": sum(r["kind"] is None for r in real), "real": len(real),
            "off_topic_refused": sum(r["kind"] is None for r in off), "off_topic": len(off), "real_handed_over": passed,
            "mean_seconds_real": sum(r["seconds"] for r in real) / len(real),
        }
        all_rows[name] = real
        print(name, json.dumps({k: round(v, 4) for k, v in summaries[name].items()}))
    last = list(CUTS)[-1]
    gain = {name: interval(all_rows[name], all_rows["reader alone"]) for name in CUTS}
    print("F1 gain, 95% intervals", gain)
    path = args.out / f"handover_benchmark-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    path.write_text(json.dumps({
        "experiment": "handover_benchmark", "commit": git_commit(), "seed": SEED, "runtime": asdict(runtime_info()), "model_sha256": file_sha256(args.model),
        "peak_rss_bytes": peak_rss_bytes(), "summaries": summaries, "gain_intervals": gain, "items": items, "asked": done, "rows": all_rows[last],
    }, indent=2))
    print(path)


if __name__ == "__main__":
    main()
