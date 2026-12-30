"""Step 14 (experimental): this project's classifier against System Zero 0.11.0.

Both choose an intent for a CLINC150 request, or "out of scope", from word
counts on a CPU. The full plan and its sources are in docs/research.md, Step 14.

Fixed before any test request is scored:

  Test: 5,500 requests (4,500 in scope, 1,000 out of scope), 151 options.
  Check: ``zero`` must reach the macro-F1 its authors report, 0.822, to within
  0.01. Nothing else is scored until it does.
  Part A: macro-F1 of ``bayes`` minus ``pack`` and minus ``zero``, 95% intervals
  from 10,000 paired resamples. Keep our classifier if it is less than 2 points
  behind both. ``zero`` leaves the rule if it is over 3 points more accurate on
  in-scope test than on in-scope validation requests.
  Part B: AUROC of the top probability for right against wrong answers. The
  definition of Step 10 stays unless ``pack`` beats ``bayes`` by at least 0.02
  with the whole interval above zero.

System Zero is not a dependency: ``--package`` names the folder it is installed in.

  python experiments/system_zero_benchmark.py check
  python experiments/system_zero_benchmark.py score
  python experiments/system_zero_benchmark.py cost

``--dry-run`` uses 300 validation requests as the test and prints no scores.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
from math import sqrt
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinyai.datasets import IntentExample, load_clinc150  # noqa: E402
from tinyai.metrics import git_commit, peak_rss_bytes, runtime_info  # noqa: E402
from tinyai.semantic import BagOfWordsNaiveBayes, BagOfWordsSoftmaxRegression, macro_f1  # noqa: E402

VERSION = "0.11.0"
SEED = 20251229
OOS = "oos"
ALPHA = 0.05  # chosen on validation in Step 3c
REPORTED, NEAR = 0.822, 0.01
LIMIT, LEAK, SIGNAL = 0.02, 0.03, 0.02
DRAWS = 10_000
TARGET, FEWEST = 0.9, 30  # cut-off: Wilson lower bound and kept answers
QUESTION = "Classify the intent of this user request, or choose out of scope if none applies:"
PLAIN = "What is the intent of this request?"
CORPUS = ROOT / "data" / "clinc150" / "data_full.json"
PACKAGE = ROOT / "models" / "system-zero" / "env" / "lib" / "python3.14" / "site-packages"
Answer = tuple[str, float, bool]  # label, its probability, whether anything in the text decided it
Ask = Callable[[str], Answer]
Row = dict[str, Any]


def described(label: str) -> str:
    """An option as the Decision Index words it."""
    return "out of scope: none of the listed intents" if label == OOS else label.replace("_", " ")


def use_package(folder: Path) -> None:
    sys.path.insert(0, str(folder))
    import system_zero
    if system_zero.__version__ != VERSION:
        raise SystemExit(f"System Zero {VERSION} expected, found {system_zero.__version__}")


def read_answer(answer: Row, label_of: dict[str, str]) -> Answer:
    pick = answer["choice"]
    return label_of[pick], answer["probabilities"][pick], answer["explanation"]["by"] not in ("prior", "chance")


def zero_system(labels: Sequence[str], wording: str = QUESTION, lazy: bool = False) -> Ask:
    from system_zero import SystemZero
    model = SystemZero(lazy=lazy)
    label_of = {f"option_{i}": label for i, label in enumerate(labels)}
    criteria = {key: described(label) for key, label in label_of.items()}

    def ask(text: str) -> Answer:
        question = {"type": "choice", "instructions": f"{wording}\n{text}", "criteria": criteria}
        return read_answer(model.decide({}, {"q1": question}, explain=True)["answers"]["q1"], label_of)
    return ask


def build_pack(rows: Sequence[IntentExample], folder: Path) -> Row:
    from system_zero.packs import compile_pack
    folder.mkdir(parents=True, exist_ok=True)
    data = folder.parent / f"{folder.name}-training.csv"
    with data.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["text", "label"])
        writer.writerows((r.text, r.intent) for r in rows)
    start = time.perf_counter()
    report = compile_pack([str(data)], str(folder), question=QUESTION, licence="CC-BY-3.0")
    return {"seconds": time.perf_counter() - start, "report": json.loads(json.dumps(report, default=str))}


def pack_system(folder: Path) -> Ask:
    from system_zero.packs import Stack, load
    pack = load(str(folder))
    question = pack.manifest["questions"]["decision"]
    label_of = {key: key for key in question["criteria"]}
    stack = Stack([pack])

    def ask(text: str) -> Answer:
        answer = stack.decide(text, {"q1": question}, explain=True)["answers"]["q1"]
        if answer["explanation"].get("layer") != "pack":
            raise RuntimeError("the pack did not answer its own question")
        return read_answer(answer, label_of)
    return ask


def own_system(model: Any) -> Ask:
    def ask(text: str) -> Answer:
        result = model.predict(text)
        return result.choice, result.confidence, True
    return ask


def normal(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def sure(answers: Sequence[Answer]) -> list[float]:
    """Confidence for ranking: answers that rest on no evidence come last."""
    return [p if decided else p - 1 for _, p, decided in answers]


def wilson(right: int, n: int, z: float = 1.96) -> float:
    p = right / n
    return (p + z * z / (2 * n) - z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def cut_off(confidence: Sequence[float], right: Sequence[bool]) -> float | None:
    """Lowest confidence whose kept answers reach the target by the Wilson bound."""
    rows, best, good = sorted(zip(confidence, right), reverse=True), None, 0
    for n, (value, correct) in enumerate(rows, 1):
        good += correct
        last_of_ties = n == len(rows) or rows[n][0] < value
        if last_of_ties and n >= FEWEST and wilson(good, n) >= TARGET:
            best = value
    return best


def resampled(gold: Sequence[str], systems: dict[str, Sequence[Answer]], labels: Sequence[str], pairs: Sequence[tuple[str, str]]) -> dict[str, Row]:
    """Differences in macro-F1 and AUROC with 95% intervals, resampling requests in pairs."""
    import numpy as np
    from uncertainty_benchmark import fast_auroc
    place = {label: i for i, label in enumerate(labels)}
    y = np.array([place[g] for g in gold])
    guess = {k: np.array([place[a[0]] for a in v]) for k, v in systems.items()}
    doubt = {k: -np.array(sure(v)) for k, v in systems.items()}

    def f1(name: str, idx: Any) -> float:
        g, p = y[idx], guess[name][idx]
        size = len(labels)
        hit = np.bincount(g[g == p], minlength=size)
        total = np.bincount(g, minlength=size) + np.bincount(p, minlength=size)
        return float(np.divide(2 * hit, total, out=np.zeros(size), where=total > 0).mean())

    def signal(name: str, idx: Any) -> float:
        return fast_auroc(doubt[name][idx], guess[name][idx] != y[idx])

    everything, rng, out = np.arange(len(y)), np.random.default_rng(SEED), {}
    draws = [rng.integers(0, len(y), len(y)) for _ in range(DRAWS)]
    for measure, compute in (("macro_f1", f1), ("auroc", signal)):
        whole = {k: compute(k, everything) for k in systems}
        drawn = {k: np.array([compute(k, d) for d in draws]) for k in {k for pair in pairs for k in pair}}
        out[measure] = {"values": whole, "differences": {}}
        for a, b in pairs:
            low, high = np.percentile(drawn[a] - drawn[b], [2.5, 97.5])
            out[measure]["differences"][f"{a} minus {b}"] = {"difference": whole[a] - whole[b], "low": float(low), "high": float(high)}
    return out


def summary(rows: Sequence[IntentExample], answers: Sequence[Answer], validation: Sequence[IntentExample], on_validation: Sequence[Answer], labels: Sequence[str]) -> Row:
    right = [r.intent == a[0] for r, a in zip(rows, answers, strict=True)]
    inside = [ok for r, ok in zip(rows, right) if r.intent != OOS]
    outside = [ok for r, ok in zip(rows, right) if r.intent == OOS]
    cut = cut_off(sure(on_validation), [r.intent == a[0] for r, a in zip(validation, on_validation, strict=True)])
    kept = [ok for c, ok in zip(sure(answers), right) if cut is not None and c >= cut]
    on_val = [r.intent == a[0] for r, a in zip(validation, on_validation) if r.intent != OOS]
    said_oos = sum(a[0] == OOS for a in answers)
    return {
        "macro_f1": macro_f1([r.intent for r in rows], [a[0] for a in answers], labels), "accuracy": statistics.mean(right),
        "accuracy_in_scope": statistics.mean(inside) if inside else None, "recall_out_of_scope": statistics.mean(outside) if outside else None,
        "said_out_of_scope": said_oos, "accuracy_in_scope_validation": statistics.mean(on_val),
        "undecided": sum(not a[2] for a in answers), "cut_off": cut, "kept": len(kept) / len(rows), "accuracy_kept": statistics.mean(kept) if kept else None,
    }


def cost_child(name: str, texts: Path, package: Path, work: Path, labels: Sequence[str]) -> None:
    """In a new process: build one system, answer once, say so, then time single requests."""
    if name in ("zero", "zero-lazy"):
        use_package(package)
        ask = zero_system(labels, lazy=name == "zero-lazy")
    elif name == "pack":
        use_package(package)
        ask = pack_system(work / "clinc")
    else:
        ask = own_system(BagOfWordsNaiveBayes.from_state(json.loads((work / "bayes.json").read_text())))
    requests = json.loads(texts.read_text())
    ask(requests[0])
    print("ready", flush=True)
    seconds = []
    for text in requests:
        start = time.perf_counter()
        ask(text)
        seconds.append(time.perf_counter() - start)
    seconds.sort()
    print(json.dumps({"median_ms": 1000 * statistics.median(seconds), "p95_ms": 1000 * seconds[int(0.95 * len(seconds))], "peak_rss_bytes": peak_rss_bytes()}))


def cost(args: argparse.Namespace, texts: Path) -> Row:
    out: Row = {}
    for name in ("bayes", "pack", "zero", "zero-lazy"):
        starts, last = [], {}
        for _ in range(5):
            start = time.perf_counter()
            with subprocess.Popen([sys.executable, __file__, "cost-child", "--system", name, "--texts", str(texts), "--package", str(args.package), "--work", str(args.work)],
                                  stdout=subprocess.PIPE, text=True) as child:
                assert child.stdout is not None
                if child.stdout.readline().strip() != "ready":
                    raise SystemExit(f"{name} did not start")
                starts.append(time.perf_counter() - start)
                last = json.loads(child.stdout.readline())
        out[name] = {"first_answer_seconds": statistics.median(starts), **last}
    code = [p for p in (args.package / "system_zero").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    out["bayes"]["disk_bytes"] = (args.work / "bayes.json").stat().st_size
    out["pack"]["disk_bytes"] = sum(p.stat().st_size for p in (args.work / "clinc").rglob("*") if p.is_file())
    out["zero"]["disk_bytes"] = sum(p.stat().st_size for p in code)
    return out


def save(name: str, content: Row, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    path.write_text(json.dumps({"experiment": "system_zero_benchmark", "commit": git_commit(), "runtime": asdict(runtime_info()), "system_zero": VERSION, **content}, indent=1))
    print(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["check", "score", "cost", "cost-child"])
    parser.add_argument("--package", type=Path, default=PACKAGE)
    parser.add_argument("--work", type=Path, default=ROOT / "models" / "system-zero" / "work", help="folder for the pack and the saved classifier")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--system", help=argparse.SUPPRESS)
    parser.add_argument("--texts", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    data = load_clinc150(CORPUS)
    labels = sorted([*data.labels, OOS])
    if args.step == "cost-child":
        cost_child(args.system, args.texts, args.package, args.work, labels)
        return
    training, validation, test = [*data.train, *data.oos_train], [*data.validation, *data.oos_validation], [*data.test, *data.oos_test]
    if args.dry_run:
        test = validation[::11][:290] + validation[-10:]
    name = "system-zero-dry-run" if args.dry_run else "system-zero"
    use_package(args.package)
    args.work.mkdir(parents=True, exist_ok=True)
    if args.step == "check":
        ask = zero_system(labels)
        answers = [ask(r.text) for r in test]
        found = macro_f1([r.intent for r in test], [a[0] for a in answers], labels)
        passed = abs(found - REPORTED) <= NEAR
        save(f"{name}-check", {"macro_f1": found, "reported": REPORTED, "passed": passed, "answers": answers}, args.out)
        print("dry run" if args.dry_run else f"zero macro-F1 {found:.4f}, reported {REPORTED}, passed: {passed}")
        return
    if args.step == "cost":
        texts = args.work / "requests.json"
        texts.write_text(json.dumps([r.text for r in test]))
        spent = cost(args, texts)
        save(f"{name}-cost", {"cost": spent, "requests": len(test)}, args.out)
        print(json.dumps(spent, indent=1))
        return
    checks = sorted(args.out.glob(f"{name}-check-*.json"))
    if not checks or not (args.dry_run or json.loads(checks[-1].read_text())["passed"]):
        raise SystemExit("run `check` first; it must pass")
    start = time.perf_counter()
    bayes = BagOfWordsNaiveBayes(alpha=ALPHA).fit(training, labels)
    train_seconds: Row = {"bayes": time.perf_counter() - start}
    (args.work / "bayes.json").write_text(json.dumps(bayes.state()))
    start = time.perf_counter()
    softmax = BagOfWordsSoftmaxRegression(l2=0.0).fit(training, labels)
    train_seconds["softmax"] = time.perf_counter() - start
    built = build_pack(training, args.work / "clinc")
    train_seconds["pack"] = built["seconds"]
    asks = {"bayes": own_system(bayes), "pack": pack_system(args.work / "clinc"), "zero": zero_system(labels),
            "softmax": own_system(softmax), "zero-plain-wording": zero_system(labels, PLAIN)}
    answers = {k: [ask(r.text) for r in test] for k, ask in asks.items()}
    on_validation = {k: [ask(r.text) for r in validation] for k, ask in asks.items()}
    systems = {k: summary(test, answers[k], validation, on_validation[k], labels) for k in asks}
    pairs = [("bayes", "pack"), ("bayes", "zero"), ("pack", "zero"), ("bayes", "softmax")]
    gold = [r.intent for r in test]
    compared = resampled(gold, answers, labels, pairs)
    for k in asks:
        assert abs(compared["macro_f1"]["values"][k] - systems[k]["macro_f1"]) < 1e-9
    seen = {normal(r.text) for r in training}
    fresh = [i for i, r in enumerate(test) if normal(r.text) not in seen]
    without = {k: macro_f1([gold[i] for i in fresh], [answers[k][i][0] for i in fresh], labels) for k in asks}
    leaked = systems["zero"]["accuracy_in_scope"] - systems["zero"]["accuracy_in_scope_validation"] > LEAK
    gaps = compared["macro_f1"]["differences"]
    rivals = ["pack"] if leaked else ["pack", "zero"]
    signal = compared["auroc"]["differences"]["bayes minus pack"]
    decision = {"zero_left_out_for_leak": leaked, "keep_our_classifier": all(gaps[f"bayes minus {r}"]["difference"] > -LIMIT for r in rivals),
                "test_their_confidence": -signal["difference"] >= SIGNAL and signal["high"] < 0}
    save(f"{name}-score", {"dry_run": args.dry_run, "decision": decision, "systems": systems, "compared": compared, "macro_f1_without_repeats": without,
                           "repeats": len(test) - len(fresh), "train_seconds": train_seconds, "pack_report": built["report"],
                           "gold": gold, "answers": answers}, args.out)
    if args.dry_run:
        print("dry run: scores saved, not shown")
        return
    for k, v in systems.items():
        print(f"{k:20} macro-F1 {v['macro_f1']:.4f}  accuracy {v['accuracy']:.4f}  AUROC {compared['auroc']['values'][k]:.4f}")
    for measure in compared:
        for pair, d in compared[measure]["differences"].items():
            print(f"{measure} {pair}: {d['difference']:+.4f} (95% {d['low']:+.4f} to {d['high']:+.4f})")
    print(decision)


if __name__ == "__main__":
    main()
