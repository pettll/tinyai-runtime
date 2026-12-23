"""Steps 6 and 6b (experimental): what does tinyai-compact save on API-shaped payloads?

Synthetic payloads in the shape of common replies, not captured data. Every
output is decoded and compared before it is counted. TOON 4, the best-known public
format for this job, is measured on the same payloads with its own encoder, using
whichever of its comma and tab delimiters costs fewer tokens.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import subprocess

from normalisation_benchmark import token_totals
from tinyai.compact import decode, encode, encode_table, encode_wrapped, same_value


def payloads(rng: random.Random) -> dict[str, object]:
    names = ["Acme", "Globex", "Initech", "Umbrella", "Hooli", "Stark"]
    account = lambda n: {  # noqa: E731
        "attributes": {"type": "Account", "url": f"/services/data/v62.0/sobjects/Account/001{n:015d}"},
        "Id": f"001{n:015d}", "Name": rng.choice(names), "Industry": rng.choice(["Retail", None]),
        "AnnualRevenue": rng.randint(1, 900) * 1000.0, "CreatedDate": f"2026-0{rng.randint(1, 9)}-11T09:30:00.000+0000",
    }
    issue = lambda n: {  # noqa: E731
        "number": n, "title": f"{rng.choice(names)} import fails", "state": rng.choice(["open", "closed"]),
        **({"assignee": rng.choice(names)} if rng.random() < 0.5 else {}), "labels": rng.sample(["bug", "docs", "ci"], 2),
    }
    order = lambda n: {  # noqa: E731
        "id": 1000 + n, "total": rng.randint(5, 900),
        "customer": {"name": rng.choice(names), "address": {"city": rng.choice(["Leeds", "York"]), "zip": f"{rng.randint(1, 9999):05d}"}},
        "courier": {"name": rng.choice(["Ana", "Ben"]), "van": rng.randint(1, 40)},
    }
    # The same shape with holes: a quarter of couriers are null and a quarter of zips absent.
    def holed(n: int) -> dict[str, object]:
        record = order(n)
        if rng.random() < 0.25:
            record["courier"] = None
        if rng.random() < 0.25:
            del record["customer"]["address"]["zip"]
        return record

    first = {
        "query reply, 25 records": {"totalSize": 25, "done": True, "records": [account(n) for n in range(25)]},
        "issue list, 25 records": [issue(n) for n in range(25)],
        "log lines, 40 records": {"events": [{"ts": 1766450000 + n, "level": rng.choice(["INFO", "WARN"]), "ms": rng.randint(1, 900)} for n in range(40)]},
        "one settings object": {"theme": "dark", "limits": {"rows": 50, "retry": {"max": 3, "wait": 1.5}}, "tags": ["a", "b"]},
    }
    return {
        **first,  # drawn first, so that the step 6 numbers do not move
        "nested orders, 25 records": [order(n) for n in range(25)],
        "nested orders with holes, 25": [holed(n) for n in range(25)],
    }


def toon(value: object, directory: Path) -> list[str]:
    script = Path(__file__).resolve().parents[1] / "scripts" / "toon_encode.mjs"
    done = subprocess.run(["node", str(script), str(directory)], input=json.dumps([value]), capture_output=True, text=True, check=True)
    return json.loads(done.stdout)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokeniser-dir", type=Path, required=True)
    args = parser.parse_args()
    count = lambda text: token_totals([text], args.tokeniser_dir)["o200k_base"]  # noqa: E731
    for name, value in payloads(random.Random(20251223)).items():
        texts = {"indented": json.dumps(value, indent=2, ensure_ascii=False), "json": encode(value, layout="json")}
        for key, dotted in (("cells", False), ("dotted", True)):
            text = encode_table(value, dotted=dotted) or encode_wrapped(value, dotted=dotted)
            if text:
                texts[key] = text
        assert all(same_value(decode(text), value) for text in texts.values())
        counts = {key: count(text) for key, text in texts.items()}
        counts["toon"] = min(map(count, toon(value, args.tokeniser_dir)))
        base = counts["indented"]
        print(f"{name:<30}" + "  ".join(f"{k} {v} ({100 * (v / base - 1):+.0f}%)" for k, v in counts.items()))


if __name__ == "__main__":
    main()
