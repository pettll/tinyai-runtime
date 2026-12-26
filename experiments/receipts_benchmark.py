"""Step 7d (experimental): several records in one document.

CORD v2 receipts (CC BY 4.0): each item bought has a name, a count and a price,
and a receipt has from 1 to 22 items. The task is to return every item with its
own fields, so a price must stay with its dish. The text of a receipt is its
labelled OCR words, line by line in reading order.

  tagger   tinyai.tagger on the 800 training receipts. The first span of each
           item is a field of its own ("nm*"), so it learns where items start.
  gliner   GLiNER2 base, zero-shot, a list of "item" structures.
  llm      Qwen2.5 7B, with example receipts as earlier turns, writing JSON.
           Values not in the receipt are dropped (checked).

Scoring: in each receipt, predicted items are paired with real ones to agree on
as many fields as possible (Hungarian method). A field counts only if it is in
the item it belongs to. Values compare as in step 7 (case and spacing ignored).

Options were chosen on validation receipts (30 for the llm, which takes about
30 s a receipt) and set in CHOSEN. How lines are built was chosen on training
and validation receipts; the regrouping ceiling of both ways was also seen on
the test labels, which bounds every system the same way. Fixed before any
system read a test receipt:

  Primary: item F1 of the tagger minus the llm on the 100 test receipts, both
  checked against the text, 95% interval from 10,000 paired resamples of
  receipts. The check also helps the tagger: where it joins pieces of a name
  from two lines that do not belong together, the result is not in the text.
  About 1% of real values are written in pieces, so it costs little.
  Rule: pointing holds up on documents with several records if the tagger is
  at most 3 points behind.
  Secondary: gliner; F1 with fields compared in a bag (ignoring which item
  they are in), which measures what grouping costs; receipts fully right;
  time; output tokens; values not in the text.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import glob
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any, Callable, Sequence

from comprehension_benchmark import ROOT, file_sha256
from extract_benchmark import BLANK, clean
from tinyai.metrics import git_commit, peak_rss_bytes, runtime_info
from tinyai.tagger import Span, SpanTagger

SEED = 20251226
DATA = ROOT / "data" / "cord" / "data"
FIELDS = {"nm": "name", "cnt": "count", "price": "price"}
OPTIONS: dict[str, list[str]] = {
    "tagger": ["8 epochs", "16 epochs"],
    "gliner": ["0.3", "0.5"],
    "llm": ["1 example", "3 examples", "3 examples, exact"],
}
# Validation F1: tagger 0.888 (8 epochs 0.863); gliner 0.716 (0.5: 0.715); llm
# 0.851 with 1 and with 3 examples, a tie on 30 receipts (3 differed); 3 were
# faster there (median 25.6 s against 28.9 s).
CHOSEN = {"tagger": "16 epochs", "gliner": "0.3", "llm": "3 examples"}

# Step 7f, fixed before the test receipts were run with the new prompt.
# Validation (30 receipts): 0.851, the same as the old prompt; 6 receipts
# changed, 3 for the better and 3 for the worse.
# Question: does the 7B model come within 3 points of the tagger (0.912 checked)
# when told to copy counts exactly and not to list toppings? Primary: tagger minus
# the 7B model with the new prompt, both checked, 95% paired interval. Secondary:
# the new prompt minus the old one on the same receipts. The prompt was written
# after seeing the old prompt's errors on these same test receipts, which favours
# the 7B model.
CHOSEN_7F = "3 examples, exact"
LLM_PROMPT = (
    "You read shop receipts. List every item bought, as one JSON object: "
    '{"items": [{"name": ..., "count": ..., "price": ...}]}. Copy each value exactly as it is written on the receipt. '
    '"price" is the total for that line, not the price of one. Leave out a field that is not on the receipt. '
    "Do not list toppings or extras that belong to an item, discounts, taxes or totals. Reply with the JSON only."
)

# Step 7f: the same task with an instruction about the two kinds of error the
# 7B model made on the test receipts of step 7d. Chosen after seeing them.
LLM_PROMPT_EXACT = (
    "You read shop receipts. List every item bought, as one JSON object: "
    '{"items": [{"name": ..., "count": ..., "price": ...}]}. Copy each value exactly as it is written on the receipt, '
    'character for character: if the count is written "x1", "1X" or "2 x", give exactly that, not a tidied number. '
    '"price" is the total for that line, not the price of one. If a field is not written on the receipt, leave it out: '
    "do not add a count of 1 when no count is shown. Lines under an item that add a topping, extra or option at a price of "
    "0 or no price belong to that item and are not items of their own. Do not list discounts, taxes or totals. "
    "Reply with the JSON only."
)

Item = dict[str, str]


def receipts(split: str) -> list[dict[str, Any]]:
    """Text and items of each receipt. Line breaks are kept."""
    import pyarrow.parquet as pq
    found = []
    for path in sorted(glob.glob(str(DATA / f"{split}-*.parquet"))):
        for raw in pq.read_table(path, columns=["ground_truth"]).column(0):
            words = []
            for line in json.loads(raw.as_py())["valid_line"]:
                for word in line["words"]:
                    words.append((word["row_id"], word["quad"]["x1"], word["text"], line["category"], line["group_id"], word["is_key"]))
            # Lines are CORD's own row numbers. Splitting rows by word height
            # instead was tried; on the true labels of the training and
            # validation receipts it lost more items (11 receipts against 5).
            rows: dict[int, list[Any]] = defaultdict(list)
            for word in words:
                rows[word[0]].append(word)
            text, placed = "", []
            for row in sorted(rows):
                if text:
                    text += "\n"
                for n, (_, _, word, category, group, is_key) in enumerate(sorted(rows[row], key=lambda w: w[1])):
                    if n:
                        text += " "
                    placed.append((len(text), len(text) + len(word), category, group, is_key))
                    text += word
            # Runs of neighbouring words with the same item and field become
            # spans. The first span of each item is marked: a new item starts.
            spans: list[Span] = []
            items: dict[int, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
            last = None
            for start, end, category, group, is_key in placed:
                part, _, field = category.partition(".")
                if part != "menu" or field not in FIELDS or is_key:
                    last = None
                    continue
                first = group not in items
                items[group][field].append(text[start:end])
                if last == (group, field):
                    spans[-1] = spans[-1]._replace(end=end)
                else:
                    spans.append(Span(field + ("*" if first else ""), start, end))
                last = (group, field)
            found.append({"text": text, "spans": spans, "items": [{f: " ".join(v) for f, v in fields.items()} for fields in items.values()]})
    return found


def group(text: str, spans: Sequence[Span]) -> list[Item]:
    """Items from marked spans: a new one starts at each "*"."""
    items: list[Item] = []
    for span in spans:
        field, value = span.field.rstrip("*"), text[span.start:span.end]
        if span.field.endswith("*") or not items:
            items.append({})
        items[-1][field] = (items[-1][field] + " " + value) if field in items[-1] else value
    return items


def best_pairs(score: list[list[int]]) -> list[tuple[int, int]]:
    """Pairs of rows and columns with the largest total score (Hungarian method)."""
    rows, cols = len(score), len(score[0]) if score else 0
    n = max(rows, cols)
    if not n:
        return []
    top = max(max(r) for r in score) if rows and cols else 0
    cost = [[top - (score[i][j] if i < rows and j < cols else 0) for j in range(n)] for i in range(n)]
    u, v, match, way = [0] * (n + 1), [0] * (n + 1), [0] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        match[0], j0 = i, 0
        least, used = [float("inf")] * (n + 1), [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = match[j0], float("inf"), 0
            for j in range(1, n + 1):
                if not used[j]:
                    now = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if now < least[j]:
                        least[j], way[j] = now, j0
                    if least[j] < delta:
                        delta, j1 = least[j], j
            for j in range(n + 1):
                if used[j]:
                    u[match[j]] += delta
                    v[j] -= delta
                else:
                    least[j] -= delta
            j0 = j1
            if match[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            match[j0], j0 = match[j1], j1
    return [(match[j] - 1, j - 1) for j in range(1, n + 1) if match[j] and match[j] - 1 < rows and j - 1 < cols]


def agree(a: Item, b: Item) -> int:
    return sum(f in b and clean(v) == clean(b[f]) for f, v in a.items())


def counts(found: Sequence[Item], gold: Sequence[Item]) -> tuple[int, int, int, int]:
    """Right fields when paired by item, right fields in a bag, found fields, real fields."""
    pairs = best_pairs([[agree(f, g) for g in gold] for f in found]) if found and gold else []
    right = sum(agree(found[i], gold[j]) for i, j in pairs)
    bag: dict[tuple[str, str], int] = defaultdict(int)
    for item in gold:
        for f, v in item.items():
            bag[f, clean(v)] += 1
    loose = 0
    for item in found:
        for f, v in item.items():
            if bag[f, clean(v)] > 0:
                bag[f, clean(v)] -= 1
                loose += 1
    return right, loose, sum(map(len, found)), sum(map(len, gold))


def f1(right: int, found: int, gold: int) -> float:
    return 2 * right / (found + gold) if found + gold else 1.0


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    c = [counts(r["found"], r["items"]) for r in rows]
    right, loose, found, gold = (sum(x[i] for x in c) for i in range(4))
    return {
        "f1": f1(right, found, gold), "precision": right / max(1, found), "recall": right / gold, "bag_f1": f1(loose, found, gold),
        "fields_right": right, "fields_found": found, "fields_real": gold,
        "receipts_all_right": sum(x[0] == x[2] == x[3] and len(r["found"]) == len(r["items"]) for x, r in zip(c, rows)),
        "receipts": len(rows), "items_found": sum(len(r["found"]) for r in rows), "items_real": sum(len(r["items"]) for r in rows),
        "not_in_text": sum(clean(v) not in clean(r["text"]) for r in rows for i in r["found"] for v in i.values()),
        "median_seconds": statistics.median(r["seconds"] for r in rows),
        "mean_output_tokens": statistics.mean(r.get("output_tokens", 0) for r in rows),
    }


def interval(first: Sequence[dict[str, Any]], second: Sequence[dict[str, Any]], draws: int = 10_000) -> tuple[float, float]:
    """95% interval for F1(first) - F1(second), resampling receipts in pairs."""
    pairs = [(counts(a["found"], a["items"]), counts(b["found"], b["items"])) for a, b in zip(first, second, strict=True)]
    rng, found = random.Random(SEED), []
    for _ in range(draws):
        sample = rng.choices(pairs, k=len(pairs))
        a = [sum(p[0][i] for p in sample) for i in range(4)]
        b = [sum(p[1][i] for p in sample) for i in range(4)]
        found.append(f1(a[0], a[2], a[3]) - f1(b[0], b[2], b[3]))
    found.sort()
    return found[int(0.025 * draws)], found[int(0.975 * draws)]


def checked(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**r, "found": [kept for i in r["found"] if (kept := {f: v for f, v in i.items() if clean(v) in clean(r["text"])})]} for r in rows]


def run_tagger(option: str, train: Sequence[dict[str, Any]]) -> tuple[Callable[[str], tuple[list[Item], int]], dict[str, Any]]:
    # The tagger skips line breaks, so each becomes a word of its own: "¶".
    start = time.perf_counter()
    model = SpanTagger(epochs=int(option.split()[0]), seed=SEED).fit([(r["text"].replace("\n", "¶"), r["spans"]) for r in train])
    info = {"training_seconds": time.perf_counter() - start, "parameters": model.parameters, "training_receipts": len(train)}

    def run(text: str) -> tuple[list[Item], int]:
        return group(text, model.predict(text.replace("\n", "¶"))), 0
    return run, info


def run_gliner(path: Path, option: str) -> tuple[Callable[[str], tuple[list[Item], int]], dict[str, Any]]:
    import torch
    from gliner2 import GLiNER2
    torch.set_num_threads(2)
    model = GLiNER2.from_pretrained(str(path))
    model.eval()
    schema = {"item": ["name::str::Name of an item bought", "count::str::How many were bought", "price::str::Total price of that line"]}
    names = {"name": "nm", "count": "cnt", "price": "price"}

    def run(text: str) -> tuple[list[Item], int]:
        found = model.extract_json(text, schema, threshold=float(option)).get("item") or []
        items = []
        for row in [found] if isinstance(found, dict) else found:
            item = {}
            for name, field in names.items():
                value = row.get(name)
                value = value[0] if isinstance(value, list) and value else value
                if value:
                    item[field] = str(value)
            if item:
                items.append(item)
        return items, 0
    return run, {"parameters": sum(p.numel() for p in model.parameters()), "model_sha256": file_sha256(path / "model.safetensors")}


def run_llm(path: Path, option: str, train: Sequence[dict[str, Any]]) -> tuple[Callable[[str], tuple[list[Item], int]], dict[str, Any]]:
    from llama_cpp import Llama
    llm = Llama(str(path), n_ctx=8192, n_threads=2, seed=SEED, verbose=False)
    # Examples with two to four items, drawn once.
    pool = [r for r in train if 2 <= len(r["items"]) <= 4]
    shots = random.Random(SEED).sample(pool, int(option.split()[0]))
    turns = [{"role": "system", "content": LLM_PROMPT_EXACT if option.endswith("exact") else LLM_PROMPT}]
    for shot in shots:
        reply = {"items": [{FIELDS[f]: i[f] for f in FIELDS if f in i} for i in shot["items"]]}
        turns += [{"role": "user", "content": shot["text"]}, {"role": "assistant", "content": json.dumps(reply, ensure_ascii=False)}]

    def run(text: str) -> tuple[list[Item], int]:
        done = llm.create_chat_completion([*turns, {"role": "user", "content": text}], temperature=0.0, max_tokens=1024)
        reply = done["choices"][0]["message"]["content"] or ""
        try:
            said = json.loads(reply[reply.index("{"): reply.rindex("}") + 1]).get("items") or []
        except (ValueError, AttributeError):
            said = []
        items = []
        for row in said if isinstance(said, list) else []:
            if isinstance(row, dict):
                item = {f: str(row[n]) for f, n in FIELDS.items() if row.get(n) is not None and clean(str(row[n])) not in BLANK}
                if item:
                    items.append(item)
        return items, done["usage"]["completion_tokens"]
    return run, {"model_sha256": file_sha256(path), "examples": [s["text"] for s in shots]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("system", choices=[*OPTIONS, "compare"])
    parser.add_argument("paths", type=Path, nargs="*", help="model, or result files to compare")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--option", help="try only this option (each llm option needs its own process: two 7B models do not fit)")
    parser.add_argument("--dev-receipts", type=int, default=100)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.system == "compare":
        runs = {json.loads(p.read_text())["name"]: json.loads(p.read_text())["rows"] for p in args.paths}
        for name in list(runs):
            if summarise(runs[name])["not_in_text"]:
                runs[name + " (checked)"] = checked(runs[name])
        for name, rows in runs.items():
            print(name, json.dumps({k: round(v, 4) for k, v in summarise(rows).items()}))
        names = list(runs)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                low, high = interval(runs[a], runs[b])
                print(f"F1 {a} - {b}: {summarise(runs[a])['f1'] - summarise(runs[b])['f1']:+.4f} (95% {low:+.4f} to {high:+.4f})")
        return
    train = receipts("train")
    items = receipts("validation")[: args.dev_receipts] if args.split == "dev" else receipts("test")
    options = OPTIONS[args.system] if args.split == "dev" else [CHOSEN[args.system]]
    if args.option:
        options = [args.option]
    args.out.mkdir(parents=True, exist_ok=True)
    for option in options:
        if args.system == "tagger":
            run, info = run_tagger(option, train)
            name = "tagger"
        elif args.system == "gliner":
            run, info = run_gliner(args.paths[0], option)
            name = "gliner2-base"
        else:
            run, info = run_llm(args.paths[0], option, train)
            name = args.paths[0].stem
        run("1 ES TEH 5.000\nTOTAL 5.000")  # warm up
        partial = args.out / f"receipts-{args.split}-{name}-{option.replace(' ', '-')}.partial.json"
        rows = json.loads(partial.read_text()) if partial.exists() else []
        for number, item in enumerate(items):
            if number < len(rows):
                continue
            start = time.perf_counter()
            found, tokens = run(item["text"])
            rows.append({"text": item["text"], "items": item["items"], "found": found, "output_tokens": tokens, "seconds": time.perf_counter() - start})
            if number % 10 == 9:
                partial.write_text(json.dumps(rows))
                print(f"{number + 1}/{len(items)}", flush=True)
        summary = summarise(rows)
        print(args.split, name, option, json.dumps({k: round(v, 4) for k, v in summary.items()}), "checked f1", round(summarise(checked(rows))["f1"], 4), flush=True)
        if args.split == "test":
            path = args.out / f"receipts_benchmark-{name}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
            path.write_text(json.dumps({
                "experiment": "receipts_benchmark", "name": name, "option": option, "seed": SEED, "commit": git_commit(),
                "runtime": asdict(runtime_info()), "info": info, "summary": summary, "peak_rss_bytes": peak_rss_bytes(), "rows": rows,
            }, indent=2))
            print(path)


if __name__ == "__main__":
    main()
