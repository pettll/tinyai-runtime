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

## model_resolution_benchmark.py

The step 2b experiment: adaptive predictive **model** resolution. Step 2 showed
that the gate works but that bits were the wrong escalation target, so this
driver keeps the alphabet fixed at 256 and varies the model instead. It answers
the decision gate "can a runtime choose predictive complexity dynamically within
one representation, and does that move the quality versus compute frontier?", on
the frozen step 1 split.

```text
cheap      P(byte_t | previous 4 bytes)      1 model lookup per byte
expensive  P(byte_t | previous 5 or 6 bytes) 1 model lookup per byte, larger table
```

Both are one sequential step, so step 1 and step 2's steps-per-byte axis no
longer separates them. The discriminating compute axes here are **model lookups
per byte**, measured **CPU seconds per MB** with the gate-signal cost itemised
separately from the prediction, model size and peak RSS.

None of the predictors are new. Variable-order back-off and linear pooling of
several orders are established techniques (PPM, context mixing, variable-order
Markov models). They are used here as baselines and building blocks; what is
under test is the runtime abstraction, not the algorithm.

What it does:

- reuses the step 1 setup exactly (enwik8 bytes 1,000,000 to 9,000,000,
  contiguous 80/10/10 split) and reproduces the step 1 byte baselines for
  N = 3, 4 and 5 before measuring anything else
- fits byte models for N = 2 to 6, choosing each smoothing alpha on the
  **validation** split only
- aligns every variant to the same evaluated bytes (six bytes of lead context),
  so all orders are scored on exactly the same positions
- sweeps six gate signals for escalation from N = 4 to N = 5 and to N = 6, in
  both threshold directions, over 21 validation quantiles: the free seen-check
  on the higher-order context, the base context's total count, its number of
  distinct successors, the entropy of its observed successors only, and (for
  comparison) the full 256-value entropy and the top probability, which both
  need the dense distribution that step 2 found expensive
- reports each gate under two named and distinct rules: the **validation
  minimum** and a **budget rule** (smallest validation escalation rate keeping
  90 per cent of the gain that always-escalate buys over N = 4)
- fits linear pools with one global weight vector by EM on validation
  (N4/N5, N4/N6, N4/N5/N6, and N2..N6 as the ordinary context-mixing reference)
- fits context-dependent weight tables by EM per bin on validation, binned by
  cheap signals only, with a minimum bin population so a sparse bin falls back
  to the global vector; validation and test are both reported so the
  generalisation gap is visible
- writes raw JSON to `results/` (gitignored) and prints a compact table

Run it:

```bash
python experiments/model_resolution_benchmark.py
python experiments/model_resolution_benchmark.py --slice-bytes 400000 --out /tmp/quick
```

The reusable parts (the linear pool, the EM weight fitting, the binned weight
table, the lookup accounting and the cheap context signals) live in
`tinyai.hierarchy` and `tinyai.ngram`, with tests in
`tests/test_model_resolution.py`; only the driver is here. Conclusions are in
`docs/research.md`, section "Step 2b: adaptive predictive model resolution".

## semantic_benchmark.py

The step 3c experiment: the first semantic predictor family. It answers
"can the predictor abstraction used for byte prediction carry
`P(intent | text)` over CLINC150's 150 in-scope intents, behind a deliberately
small CPU-only implementation rather than an LLM?" The predictor is a
multinomial naive Bayes bag-of-words classifier with additive smoothing
(`tinyai.semantic`, tests in `tests/test_semantic.py`) - an established
technique, used here as a baseline, with the interface rather than the
algorithm under test. It fits on the official train split, selects the
smoothing alpha on validation only, scores test once, and excludes the `oos_*`
portions entirely (a stated scope limit for 3c). The driver evaluates a **list**
of named predictor families described by a factory and a hyperparameter grid, so
the step 3d family is one appended `Family` entry rather than a redesign. It
reports accuracy, macro-F1 (implemented in
`tinyai.semantic`, stdlib only), model size, stored `(word, label)` entries,
training time, cold and warm per-query latency, batch throughput, peak RSS and
a mean-confidence-on-correct-versus-incorrect calibration signal, against the
random (1/150) and majority-class baselines, writing raw JSON to `results/`.
Run it with `python experiments/semantic_benchmark.py`, and
`--alpha-grid 0.01,0.1,1.0`, `--out /tmp/quick` or `--no-numpy` (the pure-Python
reference path) to vary it. The CLINC150 file comes from
`scripts/fetch_clinc150.py`. Conclusions are in `docs/research.md`, section
"Step 3: real decision benchmark".

Step 3d appends the **second** predictor family,
`BagOfWordsSoftmaxRegression`: multinomial (softmax) logistic regression over
the *same* `tinyai.semantic.tokenise` bag of word counts and the same
train-only vocabulary, trained from zero-initialised weights by full-batch
gradient descent with heavy-ball momentum, with an L2 penalty as its single
validation-selected tunable. It is structurally different from a count table -
iterative optimisation with a convergence test and dense real-valued weights,
rather than one counting pass over a sparse integer table - which is what puts
the `fit`/`predict` interface under real strain. Also an established technique,
also claimed as nothing new. Unlike the naive Bayes family it **requires numpy**
(the optional `experiments` extra) and has no pure-Python path, so it ignores
`--no-numpy`. Adding it changed one import line and appended one `Family` entry;
the driver's evaluation logic was not touched. Its training is deterministic by
construction: zero initialisation, full batch, fixed step size and iteration
cap, no sampling and no seed consumed.

## normalisation_benchmark.py

The step 5 experiment: which cheap transformations of an input lower its token
count before a token-billed model, and what do they do to its meaning? It covers
spelling repair, surface grammar, stop words, opaque encodings and structured
payload formats. It needs Node.js for the tokenisers; no network at run time.

```bash
npm i --prefix /tmp/tok gpt-tokenizer@4.1.2 @anthropic-ai/tokenizer@0.0.4
python experiments/normalisation_benchmark.py --tokeniser-dir /tmp/tok
```

The corrector lives in `tinyai.normalise`. Conclusions are in
`docs/research.md`, section "Step 5".

## safe_normalisation_benchmark.py

Steps 5b and 5c: a corrector scored on damage to clean text, and the lossless
compactor in `tinyai.compact`. Same setup and `--tokeniser-dir` as above.

## comprehension_benchmark.py

Step 5d: the same records and questions in indented JSON, compact JSON and a
table, answered by a local GGUF model. Needs `llama-cpp-python` and a model file
in `models/` (gitignored). Without `--model` it checks the harness only. A
stopped run continues from its last finished payload.

## missing_benchmark.py and compact_payloads.py

Step 5e repeats the presence questions of step 5d on new records, with a table
whose gaps say "none". Step 6 counts tokens for `tinyai-compact` on synthetic
API-shaped payloads.

## distillation_benchmark.py

Step 11, part A: the 7B model labels requests and the tagger is trained on its
answers. Needs the SNIPS files, `llama-cpp-python` and the two model files of
Step 5d, whose hashes are checked. On a Mac, `llama-cpp-python` 0.3.38 ignores
`-DGGML_METAL=off`; for a CPU-only build, change that setting in its own
`CMakeLists.txt`.

```bash
python experiments/distillation_benchmark.py label MODEL.gguf --timing  # 20 development requests
python experiments/distillation_benchmark.py label MODEL.gguf           # hours; carries on if stopped
python experiments/distillation_benchmark.py score
```

`--dry-run` on `label` and then `score` checks the harness without a model.

## system_zero_benchmark.py

Step 14: this project's naive Bayes classifier against System Zero 0.11.0 on
CLINC150 with its out-of-scope requests. Needs numpy, the CLINC150 file and
`sr-zero==0.11.0` in a folder of its own, given with `--package`. System Zero is not
a dependency of this project, and its rule tables have their own licence terms.

```bash
python experiments/system_zero_benchmark.py check  # must reach the figure its authors report
python experiments/system_zero_benchmark.py score
python experiments/system_zero_benchmark.py cost
```

`--dry-run` on each step uses 300 validation requests and shows no scores.
