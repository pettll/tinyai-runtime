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
