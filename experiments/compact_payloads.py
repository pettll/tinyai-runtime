"""Step 6 (experimental): what does tinyai-compact save on API-shaped payloads?

Synthetic payloads in the shape of common replies, not captured data. Every
output is decoded and compared before it is counted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from normalisation_benchmark import token_totals
from tinyai.compact import decode, encode, same_value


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
    return {
        "query reply, 25 records": {"totalSize": 25, "done": True, "records": [account(n) for n in range(25)]},
        "issue list, 25 records": [issue(n) for n in range(25)],
        "log lines, 40 records": {"events": [{"ts": 1766450000 + n, "level": rng.choice(["INFO", "WARN"]), "ms": rng.randint(1, 900)} for n in range(40)]},
        "one settings object": {"theme": "dark", "limits": {"rows": 50, "retry": {"max": 3, "wait": 1.5}}, "tags": ["a", "b"]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokeniser-dir", type=Path, required=True)
    args = parser.parse_args()
    for name, value in payloads(random.Random(20251223)).items():
        texts = {
            "indented": json.dumps(value, indent=2, ensure_ascii=False),
            "json": encode(value, layout="json"),
            "table": encode(value, layout="table"),
            "table_none": encode(value, layout="table", missing="none"),
        }
        assert all(same_value(decode(text), value) for text in texts.values())
        counts = {key: token_totals([text], args.tokeniser_dir)["o200k_base"] for key, text in texts.items()}
        base = counts["indented"]
        print(f"{name:<26}" + "  ".join(f"{k} {v} ({100 * (v / base - 1):+.0f}%)" for k, v in counts.items()))


if __name__ == "__main__":
    main()
