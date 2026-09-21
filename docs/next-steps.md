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
- [ ] **PENDING** Frozen train/test split with fixed seeds.
- [ ] **PENDING** Resource metrics in `metrics.py`: peak RSS, model size, cold and warm latency, hardware and runtime versions.
- [ ] **PENDING** Reusable N-gram predictor working over any representation, with smoothing, held-out cross entropy and accuracy.
- [ ] **PENDING** Baselines: random, frequency (N = 0), byte-level equivalent.
- [ ] **PENDING** Sweep N = 0, 1, 2, 4, 8, 16 for bits, with the matching byte sweep.
- [ ] **PENDING** Raw JSON results in `results/` (gitignored), summary in `docs/research.md`.
- [ ] **PENDING** Written conclusion for the decision gate.

## Step 2: real decision benchmark

- [ ] **PENDING** Choose a public intent or classification dataset (check licence first).
- [ ] **PENDING** Compare the current baseline, unigram/naive Bayes and a character n-gram model on accuracy and latency.

## Step 3: extract interfaces

- [ ] **PENDING** Introduce `Predictor` and `Representation` protocols only once two predictors exist.
- [ ] **PENDING** Choose between Phase 2 (tiny neural bit predictor) and Phase 3 (uncertainty-based refinement) based on Step 1 results.

## Work log

- 2026-09-21: repository initialised, first commit pushed to a private GitHub repository.
- 2026-09-21: Step 0 completed (code fixes and the corpus script; 16 tests pass, `python -m tinyai` warning-free, enwik8 SHA-256 matches). Fixed unreachable `HTTPError` branch in the fetch script.
- NOTE: enwik8 SHA-256 was recorded on first download (trust on first use). PENDING: cross-check against an independently published value.
