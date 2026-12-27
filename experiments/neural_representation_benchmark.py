"""Step 8 (experimental): one small network, three ways of writing the text.

Proposed by the user on 2026-12-23. Step 1 measured what counting finds in the
same text written as bits and as bytes. A count table cannot share what it
learns between contexts; a network can. This step trains the same small
network on the same text written three ways and scores each in bits per
original byte, so a smaller number means the text was predicted better.

  byte     each byte is one symbol (256 values)
  base64   the text in base64, each character one symbol (64 values),
           4 characters for every 3 bytes
  bit      each bit is one symbol (2 values), most significant bit first as in
           Step 1, 8 symbols for every byte

Byte-, character- and bit-level neural language models are all established
(byte-level models such as ByT5 and MambaByte, bit-level ones such as bGPT).
Nothing here is new as an algorithm; the question is only which unit this
project's small CPU predictors should use.

Data: enwik8 (SHA-256 2b49720e...c024a8), the frozen Step 1 slices, each cut
to a whole number of 3-byte groups so base64 needs no padding:
train 1,000,000 + 6,399,999 bytes, validation 7,400,000 + 799,998,
test 8,200,000 + 799,998.

Network, the same for all three: the previous 24 bytes of text as context
(24 bytes, 32 base64 characters or 192 bits), each symbol embedded so that
every byte of context gets 16 numbers (16 per byte, 12 per base64 character,
2 per bit), then two hidden layers of 512 (GELU) and a softmax over the
symbols. The parameter count differs only through the embedding table and the
output layer: about 595,000 for byte, 493,000 for base64 and 461,000 for bit.
Adam, batch 256, one pass over every training position in a shuffled order,
cosine decay after a 1% warm-up. Every representation sees the same text
once; bits therefore take 8 times as many updates and base64 4/3 as many.

Learning rate: chosen per representation from 3e-4, 1e-3 and 3e-3 by
validation bits per byte after training on the first eighth of the shuffled
positions (seed 0). Then seeds 1, 2 and 3 train on all of it.

Scoring: the first 24 bytes of a slice are not scored. Losses are summed per
3-byte group (3 byte symbols, 4 base64 characters, 24 bits), so the three
representations are scored on exactly the same bytes and can be paired.

Fixed before any test score was seen:

  Primary: test bits per byte of bit and of base64, each minus byte, each
  averaged over the three seeds, with 95% intervals from 10,000 paired block
  resamples (blocks of 1,000 groups, 3,000 bytes).
  Rule: a representation other than bytes is worth more work (a bigger
  network or a sequence model, step 8b) only if the upper end of its interval
  is below +0.05 bits per byte. Otherwise bytes stay the unit for this kind of
  model, and the answer to the user's question is no.
  Predictions, written down so they can be wrong: byte best, then base64
  within 0.3 bits per byte of it, then bit, more than 0.3 behind.
  Secondary: the networks against Step 1's best counts (byte order 4, 2.5282;
  bit with position, order 16, 3.3397); variants given the position of the
  symbol in its byte or 4-character group (bit and base64, one seed each, the
  chosen learning rate); seed spread; training time, steps per byte, latency,
  parameters, peak memory.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "enwik8"
CORPUS_SHA256 = "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8"
RESULTS = ROOT / "results" / "neural_repr"
SLICES = {"train": (1_000_000, 6_399_999), "val": (7_400_000, 799_998),
          "test": (8_200_000, 799_998)}
CONTEXT_BYTES = 24
PER_BYTE = {"byte": 1.0, "base64": 4 / 3, "bit": 8.0}
VOCAB = {"byte": 256, "base64": 64, "bit": 2}
EMBED = {"byte": 16, "base64": 12, "bit": 2}
PHASES = {"byte": 1, "base64": 4, "bit": 8}
SYMBOLS_PER_GROUP = {"byte": 3, "base64": 4, "bit": 24}
HIDDEN = 512
BATCH = 256
LEARNING_RATES = (3e-4, 1e-3, 3e-3)
SEEDS = (1, 2, 3)
B64 = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"


def jax_versions() -> dict:
    import jax
    import optax
    return {"jax": jax.__version__, "optax": optax.__version__,
            "devices": [str(d) for d in jax.devices()]}


def context_symbols(rep: str) -> int:
    return int(CONTEXT_BYTES * PER_BYTE[rep])


def load_slice(name: str) -> bytes:
    start, size = SLICES[name]
    with open(CORPUS, "rb") as f:
        f.seek(start)
        data = f.read(size)
    if len(data) != size or size % 3:
        raise ValueError(f"bad slice {name}")
    return data


def to_stream(rep: str, data: bytes) -> np.ndarray:
    """Write the bytes as symbols of one representation (uint8)."""
    raw = np.frombuffer(data, dtype=np.uint8)
    if rep == "byte":
        return raw.copy()
    if rep == "bit":
        return np.unpackbits(raw)  # most significant bit first
    if rep == "base64":
        table = np.zeros(256, dtype=np.uint8)
        table[np.frombuffer(B64, dtype=np.uint8)] = np.arange(64, dtype=np.uint8)
        return table[np.frombuffer(base64.b64encode(data), dtype=np.uint8)]
    raise ValueError(rep)


def from_stream(rep: str, stream: np.ndarray) -> bytes:
    if rep == "byte":
        return stream.astype(np.uint8).tobytes()
    if rep == "bit":
        return np.packbits(stream).tobytes()
    if rep == "base64":
        return base64.b64decode(np.frombuffer(B64, dtype=np.uint8)[stream].tobytes())
    raise ValueError(rep)


def init_params(rep: str, phase: bool, seed: int):
    import jax
    import jax.numpy as jnp
    k = jax.random.split(jax.random.PRNGKey(seed), 4)
    width = context_symbols(rep) * EMBED[rep] + (PHASES[rep] if phase else 0)
    v = VOCAB[rep]
    return {
        "emb": jax.random.normal(k[0], (v, EMBED[rep])) * 0.1,
        "w1": jax.random.normal(k[1], (width, HIDDEN)) / math.sqrt(width),
        "b1": jnp.zeros(HIDDEN),
        "w2": jax.random.normal(k[2], (HIDDEN, HIDDEN)) / math.sqrt(HIDDEN),
        "b2": jnp.zeros(HIDDEN),
        "w3": jax.random.normal(k[3], (HIDDEN, v)) / math.sqrt(HIDDEN),
        "b3": jnp.zeros(v),
    }


def forward(params, x, ph):
    import jax
    import jax.numpy as jnp
    h = params["emb"][x].reshape(x.shape[0], -1)
    if ph is not None:
        h = jnp.concatenate([h, ph], axis=1)
    h = jax.nn.gelu(h @ params["w1"] + params["b1"])
    h = jax.nn.gelu(h @ params["w2"] + params["b2"])
    return h @ params["w3"] + params["b3"]


def batch_inputs(rep: str, stream: np.ndarray, targets: np.ndarray, phase: bool):
    L = context_symbols(rep)
    x = stream[targets[:, None] + np.arange(-L, 0)[None, :]].astype(np.int32)
    ph = None
    if phase:
        ph = np.eye(PHASES[rep], dtype=np.float32)[targets % PHASES[rep]]
    return x, ph


def train(rep: str, phase: bool, lr: float, seed: int, stream: np.ndarray,
          fraction: float = 1.0):
    import jax
    import jax.numpy as jnp
    import optax
    L = context_symbols(rep)
    order = np.random.default_rng(seed).permutation(np.arange(L, len(stream)))
    order = order[: int(len(order) * fraction)]
    steps = len(order) // BATCH
    schedule = optax.warmup_cosine_decay_schedule(0.0, lr, max(1, steps // 100), steps)
    opt = optax.adam(schedule)
    params = init_params(rep, phase, seed)
    state = opt.init(params)

    def loss(p, x, ph, y):
        return optax.softmax_cross_entropy_with_integer_labels(forward(p, x, ph), y).mean()

    @jax.jit
    def step(p, s, x, ph, y):
        value, grads = jax.value_and_grad(loss)(p, x, ph, y)
        updates, s = opt.update(grads, s, p)
        return optax.apply_updates(p, updates), s, value

    t0 = time.perf_counter()
    running = []
    for i in range(steps):
        targets = order[i * BATCH:(i + 1) * BATCH]
        x, ph = batch_inputs(rep, stream, targets, phase)
        params, state, value = step(params, state, jnp.asarray(x),
                                    None if ph is None else jnp.asarray(ph),
                                    jnp.asarray(stream[targets].astype(np.int32)))
        if i % 2000 == 0:
            running.append((i, float(value) / math.log(2)))
            print(f"  {rep}{'+phase' if phase else ''} lr={lr} seed={seed} "
                  f"step {i}/{steps} loss {running[-1][1]:.4f} bits/symbol "
                  f"{time.perf_counter() - t0:.0f} s", flush=True)
    jax.block_until_ready(params)
    return params, {"steps": steps, "train_seconds": time.perf_counter() - t0,
                    "loss_curve": running}


def group_losses(rep: str, phase: bool, params, stream: np.ndarray) -> np.ndarray:
    """Loss in bits summed per 3-byte group; unscored groups are NaN."""
    import jax
    import jax.numpy as jnp
    L = context_symbols(rep)

    @jax.jit
    def nll(x, ph, y):
        logp = jax.nn.log_softmax(forward(params, x, ph))
        return -jnp.take_along_axis(logp, y[:, None], axis=1)[:, 0] / math.log(2)

    out = np.zeros(len(stream), dtype=np.float64)
    targets_all = np.arange(L, len(stream))
    for i in range(0, len(targets_all), 4096):
        targets = targets_all[i:i + 4096]
        x, ph = batch_inputs(rep, stream, targets, phase)
        out[targets] = np.asarray(nll(jnp.asarray(x), None if ph is None else jnp.asarray(ph),
                                      jnp.asarray(stream[targets].astype(np.int32))))
    groups = out.reshape(-1, SYMBOLS_PER_GROUP[rep]).sum(axis=1)
    groups[: CONTEXT_BYTES // 3] = np.nan
    return groups


def latency(rep: str, phase: bool, params, stream: np.ndarray, seed: int) -> dict:
    import jax
    import jax.numpy as jnp
    fn = jax.jit(lambda x, ph: jax.nn.softmax(forward(params, x, ph)))
    rng = np.random.default_rng(seed)
    picks = rng.integers(context_symbols(rep), len(stream), size=1001)
    x, ph = batch_inputs(rep, stream, picks, phase)

    def one(i):
        p = None if ph is None else jnp.asarray(ph[i:i + 1])
        return fn(jnp.asarray(x[i:i + 1]), p).block_until_ready()

    t = time.perf_counter()
    one(0)
    cold = time.perf_counter() - t
    t = time.perf_counter()
    for i in range(1, 1001):
        one(i)
    warm = (time.perf_counter() - t) / 1000
    return {"cold_us_per_step": cold * 1e6, "warm_us_per_step": warm * 1e6,
            "warm_us_per_byte": warm * 1e6 * PER_BYTE[rep]}


def run_one(rep: str, phase: bool, lr: float, seed: int, fraction: float, split: str) -> Path:
    from tinyai.metrics import git_commit, peak_rss_bytes, runtime_info
    tag = f"{rep}{'-phase' if phase else ''}-lr{lr:g}-seed{seed}-f{fraction:g}"
    out = RESULTS / f"{tag}.json"
    if out.exists():
        print(f"skip {tag} (done)")
        return out
    RESULTS.mkdir(parents=True, exist_ok=True)
    train_stream = to_stream(rep, load_slice("train"))
    params, info = train(rep, phase, lr, seed, train_stream, fraction)
    scored = {}
    for name in ("val",) + (("test",) if split == "test" else ()):
        data = load_slice(name)
        stream = to_stream(rep, data)
        t = time.perf_counter()
        g = group_losses(rep, phase, params, stream)
        n_bytes = 3 * int(np.isfinite(g).sum())
        scored[name] = {"bits_per_byte": float(np.nansum(g) / n_bytes),
                        "scored_bytes": n_bytes,
                        "eval_seconds": time.perf_counter() - t}
        np.save(RESULTS / f"{tag}-{name}.npy", g.astype(np.float32))
    n_params = int(sum(np.asarray(v).size for v in params.values()))
    record = {
        "step": "8", "representation": rep, "phase": phase, "learning_rate": lr,
        "seed": seed, "fraction": fraction, "context_bytes": CONTEXT_BYTES,
        "context_symbols": context_symbols(rep), "steps_per_byte": PER_BYTE[rep],
        "parameters": n_params, "model_bytes_float32": 4 * n_params,
        **info, "scores": scored,
        "latency": latency(rep, phase, params, to_stream(rep, load_slice("test")), seed),
        "peak_rss_bytes": peak_rss_bytes(), "commit": git_commit(),
        "runtime": asdict(runtime_info()), "jax": jax_versions(),
        "finished": datetime.now(timezone.utc).isoformat(),
    }
    out.write_text(json.dumps(record, indent=2))
    print(f"{tag}: " + ", ".join(f"{k} {v['bits_per_byte']:.4f}" for k, v in scored.items()),
          flush=True)
    return out


def chosen_lr(rep: str) -> float:
    best = None
    for lr in LEARNING_RATES:
        r = json.loads((RESULTS / f"{rep}-lr{lr:g}-seed0-f0.125.json").read_text())
        v = r["scores"]["val"]["bits_per_byte"]
        if best is None or v < best[0]:
            best = (v, lr)
    return best[1]


def block_interval(diff: np.ndarray, seed: int = 20261227, n: int = 10_000,
                   block: int = 1_000) -> tuple[float, float, float]:
    """Mean per-byte difference and 95% interval from block resampling."""
    blocks = [diff[i:i + block] for i in range(0, len(diff), block)]
    sums = np.array([b.sum() for b in blocks])
    sizes = np.array([len(b) for b in blocks])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(blocks), size=(n, len(blocks)))
    boots = sums[picks].sum(axis=1) / (3 * sizes[picks].sum(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(diff.sum() / (3 * len(diff))), float(lo), float(hi)


def analyse() -> dict:
    lrs = {rep: chosen_lr(rep) for rep in VOCAB}
    mean_groups, per_seed = {}, {}
    for rep in VOCAB:
        arrays = [np.load(RESULTS / f"{rep}-lr{lrs[rep]:g}-seed{s}-f1-test.npy").astype(np.float64)
                  for s in SEEDS]
        per_seed[rep] = [float(np.nansum(a) / (3 * np.isfinite(a).sum())) for a in arrays]
        mean_groups[rep] = np.mean(arrays, axis=0)
    keep = np.isfinite(mean_groups["byte"])
    summary = {"learning_rates": lrs, "test_bits_per_byte_by_seed": per_seed,
               "test_bits_per_byte_mean_of_seeds": {
                   rep: float(mean_groups[rep][keep].sum() / (3 * keep.sum())) for rep in VOCAB},
               "primary": {}}
    for rep in ("bit", "base64"):
        d, lo, hi = block_interval(mean_groups[rep][keep] - mean_groups["byte"][keep])
        summary["primary"][f"{rep} minus byte"] = {
            "difference": d, "ci95": [lo, hi], "rule_met": hi < 0.05}
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["check", "tune", "main", "phase", "analyse"])
    args = ap.parse_args()
    if args.stage == "check":
        digest = hashlib.sha256(CORPUS.read_bytes()).hexdigest()
        assert digest == CORPUS_SHA256, digest
        for name in SLICES:
            data = load_slice(name)
            for rep in VOCAB:
                s = to_stream(rep, data)
                assert len(s) == len(data) * PER_BYTE[rep], (rep, name)
                assert from_stream(rep, s) == data, (rep, name)
        print("corpus and round trips ok")
    elif args.stage == "tune":
        for rep in VOCAB:
            for lr in LEARNING_RATES:
                run_one(rep, False, lr, 0, 0.125, "val")
        print({rep: chosen_lr(rep) for rep in VOCAB})
    elif args.stage == "main":
        for rep in ("byte", "base64", "bit"):
            for seed in SEEDS:
                run_one(rep, False, chosen_lr(rep), seed, 1.0, "test")
    elif args.stage == "phase":
        for rep in ("base64", "bit"):
            run_one(rep, True, chosen_lr(rep), SEEDS[0], 1.0, "test")
    else:
        summary = analyse()
        out = RESULTS / "summary.json"
        out.write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
