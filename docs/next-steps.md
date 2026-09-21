# Next Steps

Living work log. Every step is annotated here as it starts, changes or finishes.
Documentation language for this project: English (GB).

Status markers: **DONE**, **IN PROGRESS**, **PENDING**, **BLOCKED**.

## Findings from the initial review (2026-09-21)

1. The README example (`"My card was charged twice."`) returns `technical support`. The reference model scores trigram overlap with the label strings, plus a bias towards longer labels.
2. `experiments/bit_prediction.py` trains and evaluates on the same 1,360 bits, so its 0.9957 bits/bit is in-sample. It lacks the baselines and resource metrics required by the benchmark protocol.
3. An N=16 context has up to 65,536 states, so the N sweep needs a corpus of megabytes, not 1,360 bits.
4. The project had no repository of its own (git resolved to a repository in the home directory).
5. `numpy` is a declared core dependency and is not imported anywhere.
6. `python -m tinyai.decision` emits a `RuntimeWarning`.
7. Tests do not cover duplicate or empty choices, invalid bit or byte input, or `metrics.py`.
8. The roadmap is duplicated in `README.md` and `docs/roadmap.md`.

## Step 0: housekeeping

- [x] **DONE** Initialise the repository, make the first commit, publish as a private GitHub repository (`pettll/tinyai-runtime`, branch `main`).
- [x] **DONE** Move `numpy` out of the core dependencies (optional `experiments` extra).
- [x] **DONE** Fix the `RuntimeWarning` from `python -m tinyai.decision`.
- [x] **DONE** Add missing validation tests (duplicate choices, empty choices, invalid bits and bytes, `Timer`).
- [x] **DONE** Make the README example produce a correct result, and state clearly that the model is a baseline.
- [x] **DONE** Remove the duplicated roadmap from `README.md` (keep `docs/roadmap.md` as the single source).


## Step 1: valid bit and byte benchmark

Decision gate: how much exploitable structure does bit-level context give compared with bytes, and at what cost in sequential steps?

- [x] **DONE** Corpus: enwik8 fetched by `scripts/fetch_corpus.py`, size and SHA-256 verified, licence recorded in `docs/datasets.md`, never committed (`data/` is gitignored). The benchmark itself uses a 5 to 10 MB slice; the slice offsets belong in the frozen split.
- [x] **DONE** Frozen train/test split with fixed seeds.
- [x] **DONE** Resource metrics in `metrics.py`: peak RSS, model size, cold and warm latency, hardware and runtime versions.
- [x] **DONE** Reusable N-gram predictor working over any representation, with smoothing, held-out cross entropy and accuracy.
- [x] **DONE** Baselines: random, frequency (N = 0), byte-level equivalent.
- [x] **DONE** Sweep N = 0, 1, 2, 4, 8, 16 for bits, with the matching byte sweep.
- [x] **DONE** Raw JSON results in `results/` (gitignored), summary in `docs/research.md`.
- [x] **DONE** Written conclusion for the decision gate. Result: on held-out enwik8 (8 MB slice), count-based bit models give less structure than byte models per byte, per MB and per second (best byte model 2.5282 bits/byte at N = 4; best bit model 3.3397 bits/byte with bit position at N = 16; plain 16-bit context 3.6264), at 8 sequential steps per byte. Bit position within the byte is worth more than four bits of history. Recommendation: do not build a flat neural bit predictor; try uncertainty-gated byte-to-bit refinement. Verified: 31 tests pass, benchmark rerun reproduces every figure exactly. See `docs/research.md`.
- [x] **DONE** Conceptual framing: `docs/concepts.md` (predictor, universal predictive substrate, AI type system, AI syscalls, AI runtime, AI OS), reflected in `README.md` and `docs/roadmap.md`.

## Candidate next experiments (decision needed)

- [ ] **PENDING** Decide the next experiment with the user: Step 2 below (real decision benchmark, moves towards a useful primitive) or the hierarchical byte-to-bit refinement experiment recommended by the Step 1 result (tests adaptive resolution in `docs/concepts.md`, section 4). The two are independent.
- [ ] **PENDING** Optional Step 1 follow-ups: repeat timings with error bars, try a second corpus that is clean prose (enwik8 is XML markup), try interpolated or backed-off smoothing.

## Step 2: real decision benchmark

- [ ] **PENDING** Choose a public intent or classification dataset (check licence first).
- [ ] **PENDING** Compare the current baseline, unigram/naive Bayes and a character n-gram model on accuracy and latency.

## Step 3: extract interfaces

- [ ] **PENDING** Introduce `Predictor` and `Representation` protocols only once two predictors exist (the N-gram predictor and `DecisionModel` now exist, so this is unblocked but not yet needed).
- [ ] **PENDING** Define what `uncertainty` means in a `Prediction` result (entropy of the distribution versus one minus the top probability) before adding the type. See `docs/concepts.md`, section 1.
- [ ] **PENDING** Choose between Phase 2 (tiny neural bit predictor) and Phase 3 (uncertainty-based refinement) based on Step 1 results.

## Work log

- 2026-09-21: repository initialised, first commit pushed to a private GitHub repository.
- 2026-09-21: Step 0 completed (code fixes and the corpus script; 16 tests pass, `python -m tinyai` warning-free, enwik8 SHA-256 matches). Fixed unreachable `HTTPError` branch in the fetch script.
- NOTE: enwik8 SHA-256 was recorded on first download (trust on first use). PENDING: cross-check against an independently published value.
- 2026-09-21: Step 1 completed (metrics, `ngram.py`, `experiments/ngram_benchmark.py`, results in `docs/research.md`), verified by rerunning the tests and the whole benchmark. `experiments/bit_prediction.py` removed.
- 2026-09-21: added `docs/concepts.md` and updated README and the roadmap with the conceptual framing.
