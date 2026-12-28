"""Step 10 (experimental): which "how sure am I?" signal predicts mistakes?

Every predictor here can say how sure it is, in more than one way. Before a
`Prediction` type fixes what `uncertainty` means (docs/concepts.md), this step
measures which definition best picks out the predictions that turn out wrong.
Step 7e found that handing "unsure" requests to a large model made results
worse, so it matters which signal is trusted.

Signals, computed from the predictor's own output, nothing tuned:

  top      1 - the probability of the chosen answer
  entropy  the entropy of the whole distribution, in bits
  margin   the probability of the second answer minus that of the first
           (larger means less sure)
  tagger   minus the tagger's smallest max-marginal margin (SpanTagger.margin)
           for the best kind other than "none" (reader only)
  joint    the mean of the ranks of `top` and `tagger` (reader only), the
           simplest way to join two signals on different scales

Predictors and what counts as wrong:

  reader   the request reader of step 7c (tinyai.reader, settings CHOSEN in
           pipeline_benchmark). Probabilities are its kind classifier's.
           Wrong: a real request not read fully right (kind and every field
           exact), or an off-topic request not refused.
           Requests: the 487 real ones of step 7c and the 100 off-topic ones of
           step 7e (seed SEED + 1), as in step 7e.
  network  the step 8 byte network (results/npu/byte-seed1.npz, seed 1; test
           2.22586 bits per byte). Wrong: its top guess is not the next byte.
           Bytes: the 799,974 scored bytes of the step 8 test slice.

Measure: how well each signal separates wrong from right (AUROC: 0.5 is
chance, 1.0 is perfect), with 95% intervals from paired resamples (requests;
blocks of 3,000 bytes for the network). Secondary: the share of wrong answers
among the least sure 20%; calibration of `top` (expected calibration error,
15 equal-width bins).

Fixed before any score was computed:

  D1, what `uncertainty` means. If, for both predictors, neither `entropy` nor
  `margin` beats `top` by more than 0.01 AUROC with the interval of the
  difference above zero, `uncertainty` is 1 - top probability, the simplest,
  and the one `min_confidence` already uses. If one beats it in both, that
  one. If the predictors disagree, `top`, and the disagreement is reported.
  D2, composition. If `joint` beats the better of `top` and `tagger` by at
  least 0.02 AUROC with the interval above zero, a composed predictor (such as
  the reader) should report a joined uncertainty, not its first stage's.
  Predictions, written down so they can be wrong: `margin` within 0.01 of
  `top` for both; `entropy` below `top` for the network; `tagger` the best
  single signal for the reader; `joint` 0.02 or more above it.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import time

import numpy as np

from comprehension_benchmark import ROOT
from extract_benchmark import SEED, clean
from pipeline_benchmark import CHOSEN, clinc_off_topic, fresh, make, training
from tinyai.metrics import git_commit, peak_rss_bytes, runtime_info
from tinyai.reader import _OTHER, _words_and_pairs

NETWORK = ROOT / "results" / "npu" / "byte-seed1.npz"
SLICE = (8_200_000, 799_998)
CONTEXT = 24
RESAMPLES = 10_000
BYTE_RESAMPLES = 1_000
BLOCK = 3_000


def auroc(score: np.ndarray, wrong: np.ndarray) -> float:
    """Chance that a wrong answer has a higher score than a right one (ties count half)."""
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):  # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(s))
    r[order] = ranks
    n_wrong = wrong.sum()
    n_right = len(wrong) - n_wrong
    return float((r[wrong].sum() - n_wrong * (n_wrong + 1) / 2) / (n_wrong * n_right))


def fast_auroc(score: np.ndarray, wrong: np.ndarray) -> float:
    """The same for large arrays, using scipy-free average ranks."""
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    ends = np.r_[starts[1:], len(s)]
    avg = (starts + ends - 1) / 2 + 1
    ranks = np.repeat(avg, ends - starts)
    r = np.empty(len(s))
    r[order] = ranks
    n_wrong = wrong.sum()
    n_right = len(wrong) - n_wrong
    return float((r[wrong].sum() - n_wrong * (n_wrong + 1) / 2) / (n_wrong * n_right))


def least_sure_share(score: np.ndarray, wrong: np.ndarray, share: float = 0.2) -> float:
    cut = np.quantile(score, 1 - share)
    return float(wrong[score >= cut].sum() / wrong.sum())


def ece(confidence: np.ndarray, right: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (confidence > lo) & (confidence <= hi)
        if inside.any():
            total += inside.mean() * abs(confidence[inside].mean() - right[inside].mean())
    return float(total)


def entropy(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-300, 1)
    return -(p * np.log2(q)).sum(axis=-1)


def reader_part() -> dict:
    reader = make(CHOSEN, training())
    items = fresh() + [{"intent": None, "text": t, "gold": {}}
                       for t in random.Random(SEED + 1).sample(clinc_off_topic("oos_test"), 100)]
    rows = []
    for item in items:
        reading = reader.read(item["text"])
        result = reader._kinds.predict(_words_and_pairs(item["text"]))
        probs = sorted(result.probabilities.values(), reverse=True)
        best_kind = max((k for k in result.probabilities if k != _OTHER), key=lambda k: result.probabilities[k])
        margin = reader._taggers[best_kind].margin(item["text"])
        if item["intent"] is None:
            wrong = reading.kind is not None
        else:
            right = reading.kind == item["intent"] and {k: clean(v) for k, v in reading.fields.items()} == {k: clean(v) for k, v in item["gold"].items()}
            wrong = not right
        p = np.array(list(result.probabilities.values()))
        rows.append({"wrong": wrong, "top": 1 - probs[0], "entropy": float(entropy(p)), "margin": probs[1] - probs[0],
                     "tagger": -margin, "kind_right": result.choice == (item["intent"] or _OTHER), "p_top": probs[0]})
    wrong = np.array([r["wrong"] for r in rows])
    names = ["top", "entropy", "margin", "tagger"]
    scores = {n: np.array([r[n] for r in rows], dtype=float) for n in names}
    rank = lambda a: np.argsort(np.argsort(a, kind="mergesort"), kind="mergesort") / (len(a) - 1)  # noqa: E731
    scores["joint"] = (rank(scores["top"]) + rank(scores["tagger"])) / 2
    out = {"requests": len(rows), "wrong": int(wrong.sum()),
           "auroc": {n: fast_auroc(s, wrong) for n, s in scores.items()},
           "least_sure_20_share": {n: least_sure_share(s, wrong) for n, s in scores.items()},
           "kind_ece_top": ece(np.array([r["p_top"] for r in rows]), np.array([r["kind_right"] for r in rows], dtype=float))}
    rng = np.random.default_rng(SEED)
    diffs = {k: [] for k in ("entropy-top", "margin-top", "joint-best")}
    best = "tagger" if out["auroc"]["tagger"] >= out["auroc"]["top"] else "top"
    out["best_single"] = best
    n = len(rows)
    for _ in range(RESAMPLES):
        idx = rng.integers(0, n, n)
        w = wrong[idx]
        if w.all() or not w.any():
            continue
        a = {k: fast_auroc(scores[k][idx], w) for k in ("top", "entropy", "margin", best, "joint")}
        diffs["entropy-top"].append(a["entropy"] - a["top"])
        diffs["margin-top"].append(a["margin"] - a["top"])
        diffs["joint-best"].append(a["joint"] - a[best])
    out["differences"] = {k: {"value": (out["auroc"][k.split("-")[0]] - out["auroc"][best if k.endswith("best") else "top"]),
                              "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]} for k, v in diffs.items()}
    return out


def network_part() -> dict:
    with open(ROOT / "data" / "enwik8", "rb") as f:
        f.seek(SLICE[0])
        data = f.read(SLICE[1])
    z = np.load(NETWORK)
    p = {k: z[k].astype(np.float32) for k in z.files}
    stream = np.frombuffer(data, dtype=np.uint8)
    targets = np.arange(CONTEXT, len(stream))
    tops, ents, margins, wrongs, nll = [], [], [], [], 0.0
    c = math.sqrt(2 / math.pi)
    gelu = lambda x: 0.5 * x * (1 + np.tanh(c * (x + 0.044715 * x ** 3)))  # noqa: E731  # as jax.nn.gelu
    for i in range(0, len(targets), 4096):
        t = targets[i:i + 4096]
        x = stream[t[:, None] + np.arange(-CONTEXT, 0)[None, :]]
        h = p["emb"][x].reshape(len(t), -1)
        h = gelu(h @ p["w1"] + p["b1"])
        h = gelu(h @ p["w2"] + p["b2"])
        zz = (h @ p["w3"] + p["b3"]).astype(np.float64)
        zz -= zz.max(axis=1, keepdims=True)
        pr = np.exp(zz)
        pr /= pr.sum(axis=1, keepdims=True)
        part = np.partition(pr, -2, axis=1)
        tops.append(part[:, -1])
        margins.append(part[:, -2] - part[:, -1])
        ents.append(entropy(pr))
        wrongs.append(pr.argmax(axis=1) != stream[t])
        nll += float(-np.log2(pr[np.arange(len(t)), stream[t]]).sum())
    top = np.concatenate(tops)
    wrong = np.concatenate(wrongs)
    scores = {"top": 1 - top, "entropy": np.concatenate(ents), "margin": np.concatenate(margins)}
    out = {"bytes": int(len(wrong)), "wrong": int(wrong.sum()), "bits_per_byte_check": nll / len(wrong),
           "auroc": {n: fast_auroc(s, wrong) for n, s in scores.items()},
           "least_sure_20_share": {n: least_sure_share(s, wrong) for n, s in scores.items()},
           "ece_top": ece(top, (~wrong).astype(float))}
    rng = np.random.default_rng(SEED)
    blocks = np.arange(0, len(wrong), BLOCK)
    diffs = {"entropy-top": [], "margin-top": []}
    for _ in range(BYTE_RESAMPLES):
        pick = rng.choice(blocks, len(blocks))
        idx = (pick[:, None] + np.arange(BLOCK)[None, :]).ravel()
        idx = idx[idx < len(wrong)]
        w = wrong[idx]
        a = {k: fast_auroc(scores[k][idx], w) for k in scores}
        diffs["entropy-top"].append(a["entropy"] - a["top"])
        diffs["margin-top"].append(a["margin"] - a["top"])
    out["differences"] = {k: {"value": out["auroc"][k.split("-")[0]] - out["auroc"]["top"],
                              "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]} for k, v in diffs.items()}
    return out


def decide(reader: dict, network: dict) -> dict:
    def beats(part: dict, k: str) -> bool:
        d = part["differences"][f"{k}-top"]
        return d["value"] > 0.01 and d["ci95"][0] > 0
    winners = [k for k in ("entropy", "margin") if beats(reader, k) and beats(network, k)]
    disagree = [k for k in ("entropy", "margin") if beats(reader, k) != beats(network, k)]
    j = reader["differences"]["joint-best"]
    return {"D1_uncertainty": winners[0] if winners else "top", "D1_disagreement": disagree,
            "D2_join_in_composition": j["value"] >= 0.02 and j["ci95"][0] > 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    start = time.perf_counter()
    reader = reader_part()
    print("reader", json.dumps(reader, indent=1), flush=True)
    network = network_part()
    print("network", json.dumps(network, indent=1), flush=True)
    record = {"experiment": "uncertainty_benchmark", "step": "10", "commit": git_commit(), "seed": SEED,
              "runtime": asdict(runtime_info()), "reader": reader, "network": network,
              "decision": decide(reader, network), "seconds": time.perf_counter() - start,
              "peak_rss_bytes": peak_rss_bytes()}
    path = args.out / f"uncertainty_benchmark-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    path.write_text(json.dumps(record, indent=2))
    print(json.dumps(record["decision"]), path)


if __name__ == "__main__":
    main()
