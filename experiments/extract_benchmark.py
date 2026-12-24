"""Step 7 (experimental): point at the answer, or write it out?

Fields are extracted from short requests (SNIPS custom intents, CC0) by

  tagger   tinyai.tagger, a small perceptron trained on labelled requests
  gliner   GLiNER2 base, an open 205M model that scores spans; zero-shot
  llm      a local language model that writes JSON; zero-shot

The first two return positions in the text. The intent is given, so only the
extraction is measured. Zero-shot systems see the same names and descriptions.

Each system's options were chosen on 70 requests from the training files (every
second one for the 7B llm; ``--split dev``) and then fixed in CHOSEN. Fixed before any system saw the test
requests:

  Primary: difference in micro-F1 (exact value, case ignored), gliner minus 7B
  llm, 95% interval from 10,000 paired resamples of requests. The llm is scored
  after a check that drops values that are not in the text, because that check
  costs nothing and helps it; its unchecked score is secondary.
  Rule: an ``extract`` primitive that returns positions is worth building into
  the runtime if gliner is less than 5 points behind the 7B llm on F1 and at
  least 10 times faster per request.
  Secondary: the tagger, the 1.5B llm, values that are not in the text, tokens.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any, Callable, Sequence

from comprehension_benchmark import ROOT, file_sha256
from tinyai.metrics import git_commit, peak_rss_bytes, runtime_info
from tinyai.tagger import Span, SpanTagger

SEED = 20251225
DATA = ROOT / "data" / "snips" / "2017-06-custom-intent-engines"
# intent: (what the request is, {slot: (readable name, description)})
FIELDS: dict[str, tuple[str, dict[str, tuple[str, str]]]] = {
    "AddToPlaylist": ("playlist request", {
        "music_item": ("music item", "Kind of music to add, such as song, track or album"),
        "playlist_owner": ("playlist owner", "Whose playlist it is, such as my or a person's name"),
        "playlist": ("playlist", "Name of the playlist"),
        "entity_name": ("title", "Title of the song or album to add"),
        "artist": ("artist", "Name of the artist or band"),
    }),
    "BookRestaurant": ("restaurant booking", {
        "party_size_description": ("party description", "Who is coming, described in words"),
        "party_size_number": ("party size", "Number of people"),
        "restaurant_type": ("restaurant type", "Kind of place, such as restaurant, bar or bakery"),
        "restaurant_name": ("restaurant name", "Name of the restaurant"),
        "served_dish": ("dish", "Dish that the place serves"),
        "cuisine": ("cuisine", "Style of cooking"),
        "facility": ("facility", "Something the place offers, such as parking or wifi"),
        "sort": ("ranking", "Word for how good or popular the place is, such as best"),
        "spatial_relation": ("distance", "How near the place is, such as close to"),
        "poi": ("landmark", "A place that the restaurant is near"),
        "city": ("city", "City or town"),
        "state": ("state", "State of the USA"),
        "country": ("country", "Country"),
        "timeRange": ("time", "When the booking is for"),
    }),
    "GetWeather": ("weather question", {
        "condition_description": ("weather condition", "Kind of weather, such as rain, wind or snow"),
        "condition_temperature": ("temperature", "How warm or cold, such as hot or chilly"),
        "geographic_poi": ("landmark", "Park, forest or other named place that is not a city"),
        "city": ("city", "City or town"),
        "state": ("state", "State of the USA"),
        "country": ("country", "Country"),
        "current_location": ("current location", "Words for where the speaker is, such as here"),
        "spatial_relation": ("distance", "How near the place is, such as close to"),
        "timeRange": ("time", "When the weather is asked about"),
    }),
    "PlayMusic": ("music request", {
        "artist": ("artist", "Name of the artist or band"),
        "album": ("album", "Title of the album"),
        "track": ("track", "Title of the song"),
        "playlist": ("playlist", "Name of the playlist"),
        "genre": ("genre", "Style of music"),
        "music_item": ("music item", "Kind of music to play, such as song, track or album"),
        "sort": ("ranking", "Word for which music to pick, such as top, best or latest"),
        "year": ("year", "Year or decade of the music"),
        "service": ("service", "App or website that plays the music"),
    }),
    "RateBook": ("rating", {
        "object_name": ("title", "Title of the work being rated"),
        "object_type": ("kind of work", "Kind of work, such as book, novel or album"),
        "object_part_of_series_type": ("part of a series", "Word for a part of a series, such as chapter or saga"),
        "object_select": ("which one", "Word that points at the work, such as this, current or last"),
        "rating_value": ("rating", "The rating given"),
        "best_rating": ("highest rating", "The highest rating possible"),
        "rating_unit": ("rating unit", "What the rating is counted in, such as stars or points"),
    }),
    "SearchCreativeWork": ("search", {
        "object_name": ("title", "Title of the work to find"),
        "object_type": ("kind of work", "Kind of work, such as book, song or game"),
    }),
    "SearchScreeningEvent": ("cinema question", {
        "movie_name": ("film title", "Title of the film"),
        "movie_type": ("kind of film", "Kind of film, such as animated movies or films"),
        "object_type": ("what is wanted", "What the speaker asks for, such as movie times or schedule"),
        "location_name": ("cinema name", "Name of the cinema or cinema chain"),
        "object_location_type": ("kind of cinema", "Word for the place, such as cinema or movie house"),
        "spatial_relation": ("distance", "How near the cinema is, such as nearest or in the area"),
        "timeRange": ("time", "When the film is shown"),
    }),
}
LLM_PROMPT = (
    "Extract fields from a {what}. Reply with one JSON object and nothing else. Copy each value exactly as it is "
    "written in the request. {missing}\nFields:\n{fields}"
)
MISSING = {
    "leave out": "Leave out every field that the request does not mention.",
    "null": "Give every field, and use null for each one that the request does not mention.",
}
BLANK = {"", "none", "null", "n/a", "na", "not mentioned", "not specified", "unknown"}
# Options tried on the dev requests, and the choice made there.
OPTIONS: dict[str, list[str]] = {
    "gliner": [f"{mode} {cut}" for mode in ("structure", "described entities", "named entities") for cut in (0.3, 0.5)],
    "llm": [f"{missing}, {form}" for missing in MISSING for form in ("free",)],  # "grammar" was tried on the 1.5B model: no better, no faster
    "tagger": ["8 epochs"],
}
# The llm option had the best checked F1 on 7B (0.796 against 0.724, 35 requests)
# and is used for both sizes. gliner: 0.755, the best of six on 70 requests.
CHOSEN = {"tagger": "8 epochs", "gliner": "structure 0.5", "llm": "null, free"}

Fields = dict[str, str]


def read(intent: str, name: str) -> list[tuple[str, list[Span]]]:
    path = DATA / intent / f"{name}_{intent}{'_full' if name == 'train' else ''}.json"
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    examples = []
    for query in json.loads(text)[intent]:
        whole, spans = "", []
        for part in query["data"]:
            if "entity" in part:
                lead = len(part["text"]) - len(part["text"].lstrip())
                spans.append(Span(part["entity"], len(whole) + lead, len(whole) + len(part["text"].rstrip())))
            whole += part["text"]
        examples.append((whole, spans))
    return examples


def load(split: str, per_intent: int) -> tuple[list[dict[str, Any]], dict[str, list[tuple[str, list[Span]]]]]:
    """Requests to run, and the labelled requests left for training."""
    rng, items, training = random.Random(SEED), [], {}
    for intent in FIELDS:
        train = read(intent, "train")
        held = set(rng.sample(range(len(train)), 10))
        dev = [train[i] for i in sorted(held)]
        test = rng.sample(read(intent, "validate"), per_intent)
        chosen = dev if split == "dev" else test
        seen = {text.strip().lower() for text, _ in chosen}
        training[intent] = [e for i, e in enumerate(train) if i not in held and e[0].strip().lower() not in seen]
        items += [{"intent": intent, "text": t, "gold": {s.field: t[s.start:s.end] for s in spans}} for t, spans in chosen]
    return items, training


def clean(value: str) -> str:
    return " ".join(value.lower().split()).strip(" .,!?\"'")


def make_tagger(training: dict[str, list[tuple[str, list[Span]]]], option: str) -> tuple[Callable[[str, str], tuple[Fields, int]], dict[str, Any]]:
    start = time.perf_counter()
    models = {intent: SpanTagger(epochs=int(option.split()[0])).fit(rows) for intent, rows in training.items()}
    info = {"training_seconds": time.perf_counter() - start, "parameters": sum(m.parameters for m in models.values()),
            "training_requests": sum(map(len, training.values()))}

    def run(intent: str, text: str) -> tuple[Fields, int]:
        found: Fields = {}
        for span in models[intent].predict(text):
            found.setdefault(span.field, text[span.start:span.end])
        return found, 0
    return run, info


def make_gliner(path: Path) -> tuple[Callable[[str, str, str], tuple[Fields, int]], dict[str, Any]]:
    import torch
    from gliner2 import GLiNER2
    torch.set_num_threads(2)
    model = GLiNER2.from_pretrained(str(path))
    model.eval()

    def run(intent: str, text: str, option: str) -> tuple[Fields, int]:
        what, fields = FIELDS[intent]
        mode, cut = option.rsplit(" ", 1)
        if mode == "structure":
            schema = {what: [f"{name}::str::{note}" for name, note in fields.values()]}
            answer = model.extract_json(text, schema, threshold=float(cut)).get(what) or []
            rows = [answer] if isinstance(answer, dict) else answer
        else:
            types: Any = {n: d for n, d in fields.values()} if mode.startswith("described") else [n for n, _ in fields.values()]
            rows = [model.extract_entities(text, types, threshold=float(cut))["entities"]]
        found: Fields = {}
        for slot, (name, _) in fields.items():
            for row in rows:
                value = row.get(name)
                value = value[0] if isinstance(value, list) and value else value
                if value:
                    found[slot] = str(value)
                    break
        return found, 0
    return run, {"parameters": sum(p.numel() for p in model.parameters()), "model_sha256": file_sha256(path / "model.safetensors")}


def make_llm(path: Path) -> tuple[Callable[[str, str, str], tuple[Fields, int]], dict[str, Any]]:
    from llama_cpp import Llama
    llm = Llama(str(path), n_ctx=2048, n_threads=2, seed=SEED, verbose=False)

    def run(intent: str, text: str, option: str) -> tuple[Fields, int]:
        what, fields = FIELDS[intent]
        missing, form = option.split(", ")
        prompt = LLM_PROMPT.format(what=what, missing=MISSING[missing], fields="\n".join(f"- {n}: {d}" for n, d in fields.values()))
        kind = {"type": ["string", "null"]} if missing == "null" else {"type": "string"}
        schema = {"type": "object", "properties": {n: kind for n, _ in fields.values()}, "additionalProperties": False,
                  "required": [n for n, _ in fields.values()] if missing == "null" else []}
        done = llm.create_chat_completion(
            [{"role": "system", "content": prompt}, {"role": "user", "content": text.strip()}], temperature=0.0, max_tokens=256,
            response_format={"type": "json_object", "schema": schema} if form == "grammar" else None,
        )
        reply = done["choices"][0]["message"]["content"] or ""
        try:
            answer = json.loads(reply[reply.index("{"): reply.rindex("}") + 1])
        except ValueError:  # no JSON, or cut off by max_tokens
            answer = {}
        values = {slot: answer.get(n) for slot, (n, _) in fields.items()} if isinstance(answer, dict) else {}
        kept = {k: str(v) for k, v in values.items() if v is not None and clean(str(v)) not in BLANK}
        return kept, done["usage"]["completion_tokens"]
    return run, {"model_sha256": file_sha256(path)}


def checked(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The same rows without the values that do not appear in the request."""
    return [{**r, "found": {k: v for k, v in r["found"].items() if clean(v) in clean(r["text"])}} for r in rows]


def tally(rows: Sequence[dict[str, Any]]) -> tuple[int, int, int]:
    right = sum(clean(v) == clean(r["found"].get(k, "")) for r in rows for k, v in r["gold"].items())
    return right, sum(len(r["found"]) for r in rows), sum(len(r["gold"]) for r in rows)


def f1(right: int, found: int, gold: int) -> float:
    return 2 * right / (found + gold) if found + gold else 0.0


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    right, found, gold = tally(rows)
    return {
        "f1": f1(right, found, gold), "precision": right / max(1, found), "recall": right / gold,
        "right": right, "found": found, "gold": gold,
        "requests_all_right": sum({k: clean(v) for k, v in r["found"].items()} == {k: clean(v) for k, v in r["gold"].items()} for r in rows),
        "requests": len(rows),
        "not_in_text": sum(clean(v) not in clean(r["text"]) for r in rows for v in r["found"].values()),
        "median_seconds": statistics.median(r["seconds"] for r in rows),
        "mean_output_tokens": statistics.mean(r["output_tokens"] for r in rows),
    }


def interval(first: Sequence[dict[str, Any]], second: Sequence[dict[str, Any]], draws: int = 10_000) -> tuple[float, float]:
    """95% interval for F1(first) - F1(second), resampling requests in pairs."""
    rng = random.Random(SEED)
    pairs = [(tally([a]), tally([b])) for a, b in zip(first, second, strict=True)]
    found = []
    for _ in range(draws):
        sample = rng.choices(pairs, k=len(pairs))
        found.append(f1(*map(sum, zip(*(p[0] for p in sample)))) - f1(*map(sum, zip(*(p[1] for p in sample)))))
    found.sort()
    return found[int(0.025 * draws)], found[int(0.975 * draws)]


def compare(paths: Sequence[Path]) -> None:
    runs = {d["name"]: d for d in (json.loads(p.read_text()) for p in paths)}
    for name, run in runs.items():
        print(name, json.dumps({k: round(v, 4) for k, v in summarise(run["rows"]).items()}))
        if summarise(run["rows"])["not_in_text"]:
            runs = {**runs, name + " (checked)": {**run, "rows": checked(run["rows"])}}
    for name in runs:
        if name.endswith(" (checked)"):
            print(name, json.dumps({k: round(v, 4) for k, v in summarise(runs[name]["rows"]).items()}))
    names = list(runs)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            low, high = interval(runs[a]["rows"], runs[b]["rows"])
            print(f"F1 {a} - {b}: {summarise(runs[a]['rows'])['f1'] - summarise(runs[b]['rows'])['f1']:+.3f} (95% {low:+.3f} to {high:+.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("system", choices=[*OPTIONS, "compare"])
    parser.add_argument("paths", type=Path, nargs="*", help="model, or result files to compare")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--per-intent", type=int, default=30, help="test requests per intent")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.system == "compare":
        return compare(args.paths)
    items, training = load(args.split, args.per_intent)
    options = OPTIONS[args.system] if args.split == "dev" else [CHOSEN[args.system]]
    if args.system == "tagger":
        tag, info = make_tagger(training, options[0])
        run: Callable[[str, str, str], tuple[Fields, int]] = lambda intent, text, _: tag(intent, text)  # noqa: E731
        name = "tagger"
    else:
        run, info = (make_gliner if args.system == "gliner" else make_llm)(args.paths[0])
        name = args.paths[0].stem
    if args.system == "llm" and args.split == "dev":
        items = items[::2]  # these models take many seconds per request
    for option in options:
        run("GetWeather", "will it rain in Paris", option)  # warm up
        # A test run is saved as it goes, so that a stopped one carries on.
        partial = args.out / f"extract-{name}-{args.per_intent}.partial.json" if args.split == "test" else None
        rows = json.loads(partial.read_text()) if partial and partial.exists() else []
        for number, item in enumerate(items):
            if number < len(rows):
                assert rows[number]["text"] == item["text"]
                continue
            start = time.perf_counter()
            found, tokens = run(item["intent"], item["text"], option)
            rows.append({**item, "found": found, "output_tokens": tokens, "seconds": time.perf_counter() - start})
            if partial and number % 10 == 9:
                partial.parent.mkdir(parents=True, exist_ok=True)
                partial.write_text(json.dumps(rows))
            if number % 50 == 49:
                print(f"{number + 1}/{len(items)}", flush=True)
        summary = summarise(rows)
        print(args.split, name, option, json.dumps({k: round(v, 4) for k, v in summary.items()}),
              "checked f1", round(summarise(checked(rows))["f1"], 4), flush=True)
        if args.split == "test":
            args.out.mkdir(parents=True, exist_ok=True)
            path = args.out / f"extract_benchmark-{name}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
            path.write_text(json.dumps({
                "experiment": "extract_benchmark", "name": name, "option": option, "seed": SEED, "commit": git_commit(),
                "runtime": asdict(runtime_info()), "info": info, "summary": summary, "peak_rss_bytes": peak_rss_bytes(), "rows": rows,
            }, indent=2))
            print(path)


if __name__ == "__main__":
    main()
