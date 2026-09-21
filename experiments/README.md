# Experiments

This directory contains intentionally disposable research code. Reusable logic
belongs in `src/tinyai/` with tests in `tests/`; only the drivers live here.

## ngram_benchmark.py

The current experiment is the step 1 bit versus byte baseline:

```text
P(bit_t | previous N bits)        alphabet 2, 8 prediction steps per byte
P(byte_t | previous N bytes)      alphabet 256, 1 prediction step per byte
```

It answers the decision gate: how much exploitable statistical structure does
bit-level context give compared with byte-level context, on held-out data, and
at what cost in sequential prediction steps, latency and memory?

What it does:

- takes a fixed 8,000,000 byte slice of `data/enwik8` (default offset 1,000,000,
  which skips the XML header and the unrepresentative start of the dump) and
  splits it contiguously into 80 per cent train, 10 per cent validation and
  10 per cent test, with the offsets recorded in the results file
- fits count-based N-gram models (`tinyai.ngram`) with additive smoothing; the
  smoothing alpha is chosen on the validation split only, never on test
- runs bit models for N in {0, 1, 2, 4, 8, 16} over the MSB-first bit stream,
  plus a variant that additionally conditions on the bit position within the
  byte, and byte models for N in {0, 1, 2, 3, 4, 5}
- reports every cross entropy in both bits per bit and bits per byte, together
  with top-1 accuracy, the fraction of evaluated symbols that hit an unseen
  context, sequential steps per byte, training time, cold and warm inference
  latency, batch throughput, peak RSS, model size and stored context count
- includes the random baseline, the frequency baseline (N = 0) and, as a
  reference only, zlib level 9 and lzma preset 9 on the test slice
- writes raw JSON to `results/` (gitignored) and prints a compact table

Run it:

```bash
python experiments/ngram_benchmark.py
python experiments/ngram_benchmark.py --slice-bytes 200000 --out /tmp/quick
```

It needs numpy (the optional `experiments` extra) for the vectorised context
building and counting. The numpy path is checked against the pure-Python
reference in `tests/test_ngram.py`.

A positive result does not establish that bit-level neural models are useful. A
negative result is also valuable because it establishes the amount of
exploitable structure at this representation. The conclusions are recorded in
`docs/research.md`.

## hierarchical_benchmark.py

The step 2 experiment: adaptive predictive resolution. It answers the decision
gate "can a predictor use a cheap byte-level prediction first and invoke
bit-level prediction only when byte-level uncertainty warrants the extra
computation?", on the frozen step 1 split.

```text
cheap     P(byte_t | previous 4 bytes)                 1 sequential step per byte
expensive P(bit_t | previous 16 bits, position in byte) 8 sequential steps per byte
refined   per bit, a linear interpolation of the two    1 + 8 steps per byte
```

What it does:

- reuses the step 1 setup exactly (enwik8 bytes 1,000,000 to 9,000,000,
  contiguous 80/10/10 split) and reproduces the two step 1 baselines before
  measuring anything else
- fits both models, then chooses the smoothing alpha, the mixing weight and
  every gate threshold on the **validation** split only; all reported numbers
  are on test
- sweeps 15 thresholds for the entropy gate and 15 for the top-probability
  gate, plus seven prices for a benefit gate whose per-bin gains are estimated
  on validation, so the result is a frontier and not a single point
- adds an oracle gate (per byte, whichever branch is cheaper) reported both
  naively and with the cost of signalling the choice, and an ablation that
  swaps the bit model for a byte order-3 model under the same mixing rule
- reports bits per byte and per bit, refined fraction, mean sequential steps
  per byte, CPU seconds per MB for the vectorised path, single-call warm and
  cold latency, model size, stored contexts and peak RSS
- writes raw JSON to `results/` (gitignored) and prints compact frontier tables

Run it:

```bash
python experiments/hierarchical_benchmark.py
python experiments/hierarchical_benchmark.py --slice-bytes 400000 --out /tmp/quick
```

Memory: the bit model is counted in 500,000-byte chunks with int32 context ids
into a dense bincount accumulator and the held-out pass is chunked, so nothing
proportional to the 51,200,000-bit training stream is materialised in int64.
Measured peak RSS is 0.937 GB against 2.33 GB for `ngram_benchmark.py`.

The reusable parts (the refined distribution, the gates, the oracle and the
accounting) live in `tinyai.hierarchy` with tests in `tests/test_hierarchy.py`;
only the driver is here. Conclusions are in `docs/research.md`, section
"Step 2: adaptive predictive resolution".
