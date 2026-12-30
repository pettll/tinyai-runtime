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

## Step 2: adaptive predictive resolution (byte to bit refinement)

Decided by the user after the Step 1 result. Question: can a predictor use a cheap byte-level prediction first and invoke bit-level prediction only when byte-level uncertainty warrants the extra computation?

Design constraint (chain rule): a byte distribution already induces exact bit probabilities, so "refining with bits" only helps if the bit-level model brings different information (a longer bit context, the bit position, or a different smoothing). The experiment is therefore a cascade of two different models, not a re-expression of one.

Variants to compare, all on the frozen Step 1 split:

| Variant | Purpose |
| --- | --- |
| Byte N=4 | Step 1 baseline (cheap model alone) |
| Bit N=16 with position | Step 1 baseline (expensive model alone) |
| Always byte-to-bit | Full refinement, no gate (upper bound on compute) |
| Entropy-gated | Refine when byte-distribution entropy exceeds a threshold |
| Confidence-gated | Refine when the top byte probability is below a threshold |
| Benefit-gated (optional) | Refine when the expected gain per extra sequential step, estimated on validation, exceeds a price |
| Oracle gate | Refine only when it helps (reference upper bound, not deployable) |

Thresholds are chosen on validation only. Report bits per byte against sequential steps per byte (1 + 8 x refined fraction), CPU time per MB, peak RSS and model size. The interesting result is a point that beats Step 1's frontier: better than byte N=4 at less work than always refining.

- [x] **DONE** Hierarchical predictor and gates in `src/tinyai`, with tests (normalisation, determinism, gate boundaries, oracle never worse than either model).
- [x] **DONE** Benchmark driver, raw JSON results, frontier table in `docs/research.md` (section 'Step 2').
- [x] **DONE** Written conclusion: does adaptive resolution move the accuracy versus sequential-work frontier? Result (test, verified by rerunning the benchmark and the 59 tests): the gate works but the bit level is the wrong escalation target. Byte N=4 alone 2.5282 bits/byte; always refine with the bit model 2.4521 at 9 steps/byte; entropy-gated 2.4514 at 3.36 steps/byte (29.5 per cent refined) and 2.4334 at 5.60 steps/byte at the validation minimum, so gating beats always refining; entropy beats top probability as gate signal at every matched refine rate; practical gates keep 58.8 per cent of the oracle gain (the oracle with flag signalling cost is 3.2502, worse than byte alone). Ablation: mixing byte N=4 with byte N=3 under the same rule gives 2.4138 at 1 step/byte, beating every bit cascade. Peak RSS down from 2.33 GB to 0.92 GB. Recommendation: keep the gate, escalate to a higher-order byte model instead.
- [x] **DONE** Tracked engineering metric: peak RSS was 2.33 GB in Step 1, almost all temporary int64 context arrays. Use chunked or streaming context computation in the new driver and report the new peak.

Later, if Step 2 works: repeat the mechanism over more levels (semantic, token, character, byte, bit) rather than only byte to bit.

## Step 2b: adaptive predictive model resolution

Decided by the user after Step 2. Step 2 falsified a stronger form of the hypothesis: adaptive resolution is useful, but it does not imply moving from bytes to bits. The ablation (byte N=4 mixed with byte N=3, 2.4138 bits/byte at one step) beat every bit cascade. Before changing representation, try changing the predictor: can a runtime choose predictive complexity dynamically within one representation?

Variants, all on the frozen Step 1 split, same discipline (train, then validation selects every threshold, weight and rule, then lock, then test once):

| Variant | Purpose |
| --- | --- |
| N=4, N=5, N=6 alone | baselines (Step 1 numbers must reproduce) |
| N=5 always, N=6 always | 'always expensive' comparators |
| N4 to N5 gated, N4 to N6 gated | does the gate pay against always-expensive |
| N4/N5, N4/N6, N4/N5/N6 mixtures with global weights | static mixtures |
| Context-dependent mixture weights | adaptive mixture: predict which predictor to trust |
| Best static mixture of N=2..6 | reference for ordinary context mixing |

Design notes:

- The 256-value entropy gate cost about as much CPU as the byte prediction itself in Step 2 (0.846 versus 0.446 s/MB). Within one representation a gate must beat 'always expensive' after paying for its own signal. Test cheap signals too: total count of the N=4 context, number of distinct successors, whether the N=5 or N=6 context was seen at all, entropy over the sparse successors only.
- Every byte model is one sequential step, so steps per byte no longer separates them. Report lookups per byte, CPU time per MB, peak RSS, model size, percentage escalated, gain over N=4, and gain per extra CPU second.
- Unseen higher-order contexts (8.7 per cent at N=5 in Step 1) are a free gate signal and need explicit back-off.
- No neural models. The question is whether the abstraction works, not how strong a predictor can be.
- Novelty caveat: adaptive model selection and mixing are established (PPM, context mixing, variable-order Markov models). Step 2b uses them as a controlled experiment for the runtime abstraction, so name variants after the known technique and do not claim the algorithm as new. See README and `docs/concepts.md`.
- Keep both selection rules distinct and named: 'validation minimum' versus a budget rule.

- [x] **DONE** Generalise `tinyai.hierarchy` beyond byte-to-bit (any two or more distributions over the same alphabet), with tests.
- [x] **DONE** Benchmark driver, raw JSON results, frontier and cost table in `docs/research.md` (section 'Step 2b').
- [x] **DONE** Written conclusion (negative result, recorded plainly). Test bits per byte: N=4 alone 2.5282; N=5 always 2.5809 and N=6 always 2.6899 (both worse than N=4); best gate (N=4 context count, N4 to N5) 2.4992 at 53.7% escalation for 2.8x the CPU; global-weight N4/N5/N6 mixture 2.3583; context-dependent weights 2.3411 (beats global by 0.0172 with no generalisation gap); static N=2..6 context mixing 2.2746 at 0.345 CPU s/MB, better than every adaptive variant on both axes. Cheap gate signals (context count, 0.077 s/MB) beat the full 256-value entropy (1.293 s/MB) by 31 times per CPU second. Verified: 81 tests pass, and an independent rerun reproduced all 4,127 numeric values identically apart from timings (7 to 12% run-to-run variation). Recommendation: freeze the low-level branch and move to Step 3.
- [x] **DONE** Novelty caveat applied: variants named after the known technique (PPM-like context mixing, variable-order back-off); adaptive mixing is established.
- [ ] **PENDING** Untested in Step 2b: geometric (logarithmic) mixing, a clean-prose corpus, a truly free seen-check cost, timings with error bars.
- [x] **DONE** Write down what a `Predictor` interface must expose, based on what Step 2b actually used (distribution, cheap uncertainty signal, cost estimate, escalation). This feeds Step 4; no protocol is implemented yet.
- [ ] **PENDING** Then freeze the low-level branch and move to Step 3.

Untested in Step 2 and flagged in its caveats (fold into 2b where cheap): single-signal gate cost, timings with error bars, a clean-prose corpus.

## Documentation and publishing

- [x] **DONE** Draft articles 01 to 03 (user approved), status DRAFT. Every number in each article was checked against `docs/research.md`, and the interpretation was reviewed before status moves beyond `DRAFT`.
- [ ] **PENDING** Every new step appends a timeline row and, when verified, an article draft.
- [x] **DONE** Blog platform: deliberately undecided. Articles are plain Markdown with generic YAML front matter so they work on any platform (user decision).

## Step 3: real decision benchmark

Decided with the user (2026-09-22): proceed, dataset and licence selected before any code. The question is sharper than "classification": can the same predictor/runtime abstraction used for byte prediction (Steps 1, 2, 2b) represent a useful semantic prediction task without becoming an LLM wrapper?

Sequence:

| Sub-step | Task |
| --- | --- |
| 3a | Dataset selection and licence verification (before writing code) |
| 3b | Dataset adapter and a canonical format |
| 3c | Baseline semantic predictor |
| 3d | Evaluate multiple predictor families through the same interface |
| 3e | Compare quality, memory, CPU and model size |

Dataset criteria (3a): permissive and clearly documented licence, English text, multiple semantic classes, enough examples for a non-trivial task, train/validation/test splits or enough information to make disjoint ones correctly, no external API needed, manageable size, established use in NLP research so comparisons are meaningful. The dataset is chosen before seeing any benchmark result, not because it would produce an impressive number.

Design constraint: the predictor must not be `text -> LLM -> classification`. The interface is

```python
prediction = predictor.predict(state=text, target=Intent)
```

with a deliberately small, CPU-oriented implementation behind it, and it must be compared against at least one other predictor family behind the identical interface (for example a baseline lexical classifier, an n-gram or naive-Bayes predictor, and a tiny ML predictor), to test whether `Predictor` is an abstraction rather than a name for one algorithm.

Metrics (3e): accuracy / macro-F1 (semantic quality), model size (deployment cost), peak RAM, CPU inference time, training time, parameters or stored state (predictor complexity), confidence / calibration (uncertainty), and whether the interface itself needed changing to fit a second predictor family (the abstraction test).

Research narrative to preserve explicitly in the write-up: Step 1 (bit prediction did not beat byte prediction), Step 2 (byte-to-bit refinement helped via gating, but bit-level refinement was not the right target), Step 2b (adaptive model complexity did not beat ordinary context mixing) therefore the representation/model-complexity branch is frozen; Step 3 asks whether the abstraction generalises from `P(next byte | context)` to `P(intent | text)`.

- [x] **DONE** 3a: dataset shortlist and licence verification (`docs/dataset-shortlist.md`). Decided with the user 2026-09-22: **CLINC150**, GitHub distribution `clinc/oos-eval` `data/data_full.json`, licence CC BY 3.0 Unported (verified from the repository's own LICENSE file; the UCI mirror of the same data states CC BY 4.0, both recorded rather than one picked silently). 150 in-scope intents, official class-balanced train/validation/test split (15,000/3,000/4,500), so the Steps 1-2b validation discipline carries over. AG News and 20 Newsgroups were dropped for an unverified or non-permissive licence rather than assumed permissive.
- [x] **DONE** 3b: adapter and canonical format, with tests. `scripts/fetch_clinc150.py` (mirrors the enwik8 fetch script), `src/tinyai/datasets.py` (`IntentExample`, `ClincSplits`, `load_clinc150`, stdlib only, validates label count, oos labelling, train balance), `tests/test_datasets.py` (8 tests, synthetic fixtures, no real data file needed), `docs/datasets.md` CLINC150 section. Verified: file size and SHA-256 checked against the real download before the spec was written, diff read line by line, 89 tests pass.
- [x] **DONE** 3c: baseline semantic predictor. `src/tinyai/semantic.py` (`BagOfWordsNaiveBayes`, multinomial naive Bayes, additive smoothing, established technique stated plainly), reusing `DecisionResult` unchanged. Test accuracy 0.8751, macro-F1 0.8742 on CLINC150 (4,500 test queries, 150 classes), against a 0.0067 random/majority baseline. 1.13 MiB state, 0.0295 s training, 46 us/query warm. Full write-up in `docs/research.md`. Verified (code read line by line) and independently (112 tests, 3/3 clean runs; 131 non-timing benchmark values reproduced exactly). Explicitly a partial result: no claim that the abstraction generalises until 3d exists.
- [x] **DONE** 3d: second predictor family, `BagOfWordsSoftmaxRegression` (multinomial logistic regression, full-batch gradient descent with heavy-ball momentum, zero-initialised, deterministic, requires numpy). Test accuracy 0.8896, macro-F1 0.8893 (juxtaposed with 3c's 0.8751/0.8742, no comparison drawn; that is 3e). Driver changed by one import and one appended entry; evaluation logic untouched, proving the interface held. Honest limitation surfaced: at the selected L2 = 0, training did not converge (hit the 300-iteration cap), so the quality numbers are for a capped optimisation, stated plainly in the notebook. Verified: code read in full, 126 tests pass, driver diff confirmed minimal, arithmetic spot-checked, reproducibility rerun bit-for-bit identical on 32 non-timing values.
- [x] **DONE** 3e: comparison and conclusion. Convergence check first: 3d's locked configuration (l2=0) had not converged (hit the 300-iteration cap); refit at 3,000 iterations raised test accuracy 0.8896 to 0.9056 (still not converged) -- 3d's figures were capped-early, correctly flagged as such. Comparison kept abstraction validity (yes, with stated scope: two structurally different families, one unchanged fit/predict shape, driver changed by one import and one entry) strictly separate from predictor quality (softmax regression better by 0.014-0.030 accuracy, naive Bayes 1,657-16,899x cheaper to train, 5.4x smaller, stdlib-only). Interface strain sorted into three tiers: core contract held without qualification; six metadata properties held but two carry family-dependent meaning; training diagnostics have no home in the interface at all (the one genuine strain). Published CLINC150 figures (Larson et al., EMNLP-IJCNLP 2019, verified from ACL Anthology and ar5iv) recorded as context only, not a comparison. Five concrete recommendations for Step 4, informed by what actually strained rather than speculation. Verified: 126 tests pass, every number in the convergence-check JSON cross-checked by hand against the report, full write-up read.
- [ ] **PENDING** 3f: Banking77 single-domain replication (CC BY 4.0, verified), after 3e, to test whether the Step 3 result holds when the intent vocabulary is narrow and coherent rather than spanning several domains. Optional, not a co-primary dataset.

## Step 4: extract interfaces

## Step 4: extract interfaces

Test of the abstraction: one `predict()` contract should accommodate a PPM-style byte predictor (Step 2b), a semantic intent classifier (Step 3) and later predictors without the caller caring about the algorithm.

- [ ] **PENDING** Introduce `Predictor` and `Representation` protocols only once two predictors exist (the N-gram predictor and `DecisionModel` now exist, so this is unblocked but not yet needed).
- [ ] **PENDING** Define what `uncertainty` means in a `Prediction` result (entropy of the distribution versus one minus the top probability) before adding the type. See `docs/concepts.md`, section 1.
- [ ] **PENDING** Choose between Phase 2 (tiny neural bit predictor) and Phase 3 (uncertainty-based refinement) based on Step 1 and Step 2 results. Step 1 argues against a flat neural bit predictor.

## Step 5: input normalisation before a token-billed model

Requested by the user on 2026-12-22: a layer in front of a language model that sanitises, repairs or re-encodes input to save tokens. It fits the project because spelling repair is `P(intended word | typed word, previous word)`, the third, structurally distant predictor family that Step 3e asked for.

- [x] **DONE** `tinyai.normalise` (noisy-channel speller, established technique, stdlib only) with 8 tests; `experiments/normalisation_benchmark.py`; `scripts/count_tokens.mjs` for real tokeniser counts.
- [x] **DONE** Benchmark on CLINC150, run twice, all non-timing values identical. `o200k_base` tokens: spelling repair -2.5% to -8.6% on noisy input and -0.2% on clean; surface grammar +10.4%; base64 +301.2%; compact JSON -38.4% and TSV -59.5% against indented JSON. See `docs/research.md`, Step 5.
- [x] **DONE** Interface evidence for Step 4: `predict` returning `DecisionResult` carried a label space that changes on every call, but `fit(examples, labels)` did not apply, because there is no declared label space. The core contract from Step 3e therefore needs `fit` to be family-specific or `labels` to be optional.
- [x] **DONE** 5b: false corrections. A 100,000-word `wordfreq` list cut changes to clean text from 0.73% to 0.12% of words; most of what remains is genuine repair. Token savings on noisy input: 2.3% to 8.1%. A confidence floor did not help.
- [x] **DONE** 5c: `tinyai.compact`, lossless by checking every encoding before returning it. 36% to 64% fewer `o200k_base` tokens than indented JSON over four payload shapes; about 6,000 generated round trips pass.
- [x] **DONE** 5d: 180 questions in three formats on Qwen2.5 1.5B and 7B. No overall difference detected. Compact JSON lost nothing measurable for 35% fewer tokens. The table saved 55% and was fine for finding values, but the 7B model was worse at saying whether a field was present (36 against 47 of 60, p = 0.013, unadjusted). See `docs/research.md`.
- [x] **DONE** 5e: hypotheses fixed in `159c6be` before the run. On new records the 7B model's table score was not detectably below compact JSON (85 against 89 of 120, p = 0.50), and writing 'none' did not help it (86). The gap to indented JSON appeared again (97 against 85, p = 0.012, secondary). See `docs/research.md`.
- [x] **DONE** Rattle repository read (not built). Decision: do not port now; its checked-interface design is reused in 5c. See `docs/research.md`.

## Step 6: `tinyai-compact`

Requested by the user on 2026-12-23: turn the compactor into something people can use.

- [x] **DONE** Command and function: wrapped record lists, exact-input checks, `--decode`, `--stats`, layout choice. 27% to 49% fewer `o200k_base` tokens as compact JSON and 40% to 68% as a table on synthetic API-shaped payloads.
- [x] **DONE** 6b: nested objects as dotted columns, `--dotted`. Nested orders take 77% fewer `o200k_base` tokens than indented JSON (TOON 4.4.0: 74%), and 76% with gaps in the records (TOON: 34%). The 7B model read nested values as well as from compact JSON (105 against 104 of 120), so the rule fixed in `b3057dc` is met, but it stays off by default: that model missed 10 of 11 optional fields that were present, and the 1.5B model read these tables badly. See `docs/research.md`.
- [x] **DONE** Survey of current work on token cost: `docs/related-work-context-cost.md`.
- [x] **DONE** 7: point at values or write them out. On 210 SNIPS requests GLiNER2 scored F1 0.701 against 0.777 for Qwen2.5 7B with a source check, 76 times faster. The rule fixed in `679c04f` (less than 5 points behind) is not met, so GLiNER2 is not added. `tinyai.tagger`, trained on labels, scored 0.956 in about 0.3 ms and passed the 7B model with 50 to 100 labelled requests per kind (exploratory). See `docs/research.md`.
- [x] **DONE** 7b: ten labelled examples in the prompt raised the 7B model from F1 0.777 to 0.895, 6.1 points behind the full tagger, so the rule fixed in `6041e77` (less than 5) is not met. The tagger needs 200 to 500 labelled requests per kind to pass it, not the 50 to 100 reported in step 7. See `docs/research.md`.
- [x] **DONE** 7c: `tinyai.reader` and the command `tinyai-read` join two of the project's own predictors. On 487 unused requests, field F1 0.929 in 0.35 ms, 94.8% of off-topic requests refused. The rule fixed in `6028073` is not met: 2.7% of real requests were refused against a limit of 2%. See `docs/research.md`.
- [x] **DONE** 7e: hand-over to Qwen2.5 7B by uncertainty. Negative result: F1 fell from 0.929 to 0.916 when the least sure 20% were passed on, because the 7B model did worse on them than the reader (41 against 54 of 91 fully right). Passing on refusals only gained 0.4 points and let in more off-topic requests. The rule fixed in `15c4ad2` is not met. See `docs/research.md`.
- [x] **DONE** 7d: CORD receipts with several items. Tagger F1 0.912, Qwen2.5 7B 0.839, GLiNER2 0.678; the rule fixed in `bdfa879` is met. Grouping items cost about 1 point. Most of the 7B deficit was tidied counts (corrected 2026-12-28 to 3.1; first recorded as 3.0 points with counts compared by digits). See `docs/research.md`.
- [x] **DONE** 7f: a stricter prompt on the receipts of step 7d. Qwen2.5 7B 0.842 against 0.839 before; the tagger stays 7.0 points ahead (95% 3.5 to 11.0), so the threshold fixed in `521ce9a` is not met. Tidied counts fell from 32 to 12, but extra items rose from 4 to 15. See `docs/research.md`.
- [x] **DONE** 8 (proposed by the user on 2026-12-23): one small network (24 bytes of context, two layers of 512) trained once on the same 6.4 MB as bytes, base64 and bits. Test bits per byte, three seeds: byte 2.226, bit 2.578, base64 2.640. The rule fixed in `cf074cd` (within 0.05 of byte) is not met for either: bit +0.352 (95% +0.343 to +0.362), base64 +0.415. The network improved bits far more than bytes over Step 1's counting (0.76 against 0.30 bits per byte), but not enough. Bytes stay the unit; step 8b is not justified. See `docs/research.md`.
- [x] **DONE** 9 (proposed by the user on 2026-12-28): the Step 8 byte network on the user's M3 through Core ML. The Neural Engine was never faster than the best CPU setting (0.21 at batch 64, 0.61 at 4,096; at batch 1 Core ML did not use it). Core ML's float16 CPU path was fastest, about 24 times numpy at batch 4,096; float16 cost 0.003 bits per byte. The energy arm met the letter of the rule but the power reading was unreliable (23 of 81 settings below the rest reading), so it counts as inconclusive. The Neural Engine paid off only for a network about 9 times larger (3.9 times faster at hidden 2,048), and not at 120 times larger. No NPU path. See `docs/research.md`.
- [x] **DONE** 10 (proposed by the user on 2026-12-28): which confidence signal predicts mistakes. 1 minus the top probability was best on the byte network (AUROC 0.864; entropy and margin about 0.01 lower) and tied with margin on the reader (0.621). The tagger's own margin was the reader's best single signal (0.682); joining it with the kind's probability added +0.005 (95% -0.044 to +0.055). Per the rules fixed in `2dff123`: `uncertainty` is 1 minus the top probability, and composed predictors need not join signals. See `docs/research.md`.
- [x] **DONE 2026-12-29, negative result** 11 (proposed by the user on 2026-12-28): distillation. Qwen2.5 7B labelled 500 real requests per kind and the tagger was trained on its labels. It scored F1 0.843 against 0.917 with human labels on the same requests: 7.5 points behind (95% 6.2 to 8.7) against a limit of 5, so the rule is not met and part B, in which the model also writes the requests, is not started. The labels are worth about 133 human labels per kind. See `docs/research.md`, Step 11.
- [ ] **IDEA** 12 (raised by the user on 2026-12-28): small specialists around a model that writes, not instead of it. Tiny predictors label, sort and score; none of them writes, so a group of them does not replace a story-writing model (Step 8: the best small next-byte predictor is far from coherent text). They could take over the routine jobs around one, such as in the user's Mai app (Gemma writes children's stories on the phone; Mai light is Qwen3 1.7B trained on Gemma's stories). Each is its own experiment, planned and measured on its own, and none starts until Mai's data and answers are in (questions asked on mai #9, 2026-12-28). Candidates, most promising first:
  - **Safety pre-check.** A word-counting classifier trained on the writing model's past safe and unsafe verdicts, run on every paragraph in milliseconds, so the model's own check handles the borderline cases. It might let phones that now only get ready-made stories run the lighter model with a second opinion. Must catch nearly all of Mai's safety test cases (26 at the time) before it is trusted; a missed unsafe paragraph is the failure that matters.
    - **Tried in the Mai project, failed (reported 2026-12-29).** The bar was written beforehand. The classifier caught 17 of 50 unsafe texts with 3 false alarms on 38 harmless ones, or 35 of 50 with 13 false alarms at a looser setting. On held-aside rewrites by Gemma it caught 394 of 427. It may have learned how Gemma writes and not what is unsafe; that explanation has not been tested. The figures come from the Mai project and have not been checked here. Do not use a word-counting check for safety on this evidence.
  - **Speakers and sound cues.** The span tagger (Step 7) marking who speaks and which words should trigger a sound, trained on labels from the writing model, against the current method.
  - **Reading the parent's spoken ideas.** "Less scary", "end soon", "add a dragon": short requests of a few kinds, like the ones the Step 7c reader already sorts, including refusing the ones it does not know.
  - **Wrong-language check.** A small byte model telling Portuguese from English in microseconds.
  - Before chaining any of them: each must report its uncertainty as 1 minus the top probability (Step 10), and any hand-over between models is measured first, because Step 7e showed a poor hand-over signal made results worse.
- [ ] **PENDING** 13 (raised by the user on 2026-12-29; starts after step 11): dropping words before a larger model reads the text. Can the project's own tagger, marking each word "keep" or "drop", make a local 7B model faster on long texts without worse answers? Not a new idea: LLMLingua-2 (arXiv 2403.12968) treats compression as keep-or-drop labelling with a BERT-size model. What is open here is how small the model that chooses can be.
  - **Comparisons:** nothing dropped, common words dropped, words dropped at random, and the tagger, each at the same share of words dropped.
  - **Reading models:** Qwen2.5 7B, as in the earlier steps, and a newer, smaller one, MiniCPM5 (1B or 2B, Apache 2.0 according to its model cards, 0.7 and 1.6 GB as Q4_K_M files). This also shows whether the result depends on an older model. Choose the size before the run, use English texts (the cards list English and Chinese only), and ask the user before downloading.
  - **Measures:** answer quality, tokens read, and total time including the time to choose.
  - **Known so far (Step 5):** dropping stop words after spelling repair cut `o200k_base` tokens by 36.9 per cent and intent accuracy went from 0.8751 to 0.8580; dropping vowels raised tokens by 45.6 per cent. No language model was asked.
  - **Before any run:** read the papers in full (only search summaries have been read), choose a dataset of long texts with a suitable licence, decide where the keep-or-drop labels come from, and fix the pass mark.
  - **Also read:** arXiv 2603.12646, which shortens inputs without a neural model (TextRank, position, TF-IDF, novelty). Use it as a further comparison if its method can be reproduced.
  - **Out of scope:** learning new units from bytes (Byte Latent Transformer, arXiv 2412.09871; H-Net, arXiv 2507.07955). The gain there comes mainly from running a large model less often.
- [x] **DONE 2026-12-29, rule not met** 14 (approved by the user on 2026-12-29): System Zero 0.11.0 against our naive Bayes classifier on 5,500 CLINC150 requests, 1,000 of them out of scope. As shipped it scored a macro-F1 of 0.823 against our 0.792 (95% 2.2 to 3.9 points ahead; limit 2). By the rule, stop developing a classifier here and recommend System Zero for choosing a kind. Trained on the same requests, ours beat System Zero's method by 2.4 points and knew its own mistakes better. Decided by the user on 2026-12-30, going beyond the rule: recommend System Zero for questions it already covers, and keep ours for people with their own labels. See `docs/research.md`, Step 14.
- [ ] **PENDING** 6c: real payloads and a large hosted model, including whether a model reads the wrapped form. Needs an API key.
- [ ] **PENDING** 6d: decide whether to publish the package.

## Work log

- 2026-09-21: repository initialised, first commit pushed to a private GitHub repository.
- 2026-09-21: Step 0 completed (code fixes and the corpus script; 16 tests pass, `python -m tinyai` warning-free, enwik8 SHA-256 matches). Fixed unreachable `HTTPError` branch in the fetch script.
- NOTE: enwik8 SHA-256 was recorded on first download (trust on first use). PENDING: cross-check against an independently published value.
- 2026-09-21: Step 1 completed (metrics, `ngram.py`, `experiments/ngram_benchmark.py`, results in `docs/research.md`), verified by rerunning the tests and the whole benchmark. `experiments/bit_prediction.py` removed.
- 2026-09-21: added `docs/concepts.md` and updated README and the roadmap with the conceptual framing.
- 2026-09-21: user decided the next milestone is Step 2, adaptive predictive resolution (byte to bit refinement). The public decision benchmark moves to Step 3 and interface extraction to Step 4. Noted the chain-rule design constraint and that the claim 'bit position beats more history than N=16 alone' is unsupported (the sweep stops at N=16; supported: position improves N=16 by 0.287 bits/byte).
- 2026-09-21: Step 2 completed (`tinyai.hierarchy`, `experiments/hierarchical_benchmark.py`, results in `docs/research.md`) and verified (59 tests pass; benchmark rerun reproduces every headline figure; validation argmin points checked in the raw JSON). Fixed a misleading table label in the driver (budget rule versus validation minimum) and documented both rules.
- 2026-09-21: user decided Step 2b (adaptive predictive model resolution) is next, then Step 3.
- 2026-09-21: added the novelty caveat (established techniques, abstraction is the research question) to README and `docs/concepts.md` (name variants after the known technique, add an interface implications section).
- 2026-09-21: added `docs/timeline.md` (from the git history) and `docs/articles/`.
- 2026-09-21: user approved drafting articles 01 to 03 and decided the blog platform stays open (generic Markdown).
- 2026-09-21: Step 2b completed (`83697ab`), verified with an independent rerun. Recorded a correction to Step 2's CPU cost figures in `docs/timeline.md`.
- 2026-09-21: articles 01 to 03 drafted (`0f5b0d7`). Numbers checked against the notebook and the interpretation reviewed. Corrected a loose claim (about 30 per cent of the sequential work, actually 29.5 per cent of bytes at 3.36 of 9 steps) and front-matter commits (the commits that contain the code). Article 04 (Step 2b) is proposed and not yet drafted.
- 2026-09-22: user approved starting step 3, dataset and licence chosen before code, sequence 3a-3e, design constraint against an LLM-wrapper predictor, and comparing at least two predictor families behind one interface.
- 2026-09-22: step 3a done. User confirmed the CLINC150 GitHub distribution (CC BY 3.0 Unported) directly; a licence discrepancy between the GitHub and UCI copies of the same dataset was found and both were recorded rather than picking one. Banking77 added as step 3f, a later replication, not combined with the CLINC150 benchmark.
- 2026-09-22: step 3b done (dataset adapter). The real CLINC150 file was fetched and inspected first to fix the canonical interface, then the fetch script, adapter and tests were written from that spec. Verified (checksum, diff, test run) before committing.
- 2026-09-22: step 3c done. Interface and design constraints fixed first, then the naive-Bayes baseline implemented. An independent rerun reproduced 131 non-timing benchmark values exactly and confirmed a one-off test failure did not reproduce (a file-write race between two parallel runs, not a code bug).
- 2026-09-22: step 3d done. Design constraint fixed first (structurally different from a count model); softmax regression implemented and integrated into the existing driver with a minimal diff, and reproducibility checked. The full diff was read to confirm the driver change was minimal, the tests run, and the reported numbers spot-checked arithmetically.
- 2026-09-22: step 3e done, closing the Step 3 benchmark. Five required elements fixed first (comparison table, convergence re-check, three-tier interface analysis, abstraction-validity/quality separation, external context); a diagnostic convergence check ran on the already-locked 3d configuration (not a new selection), and the CLINC150 paper citation was verified from the ACL Anthology and arXiv. Every reported number was cross-checked against the raw JSON.
- 2026-12-22: step 5 defined by the user and its first benchmark completed. Negative results recorded: grammar polishing and opaque encodings cost tokens rather than saving them. 134 tests pass. Rattle compared from an unofficial summary only.
- 2026-12-22: steps 5b and 5c done; benchmark run twice, all non-timing values identical, 146 tests pass. Rattle repository read at `3237c14`, correcting the earlier note based on an unofficial guide.
- 2026-12-23: step 5d done on two local models. Four public write-ups of steps 1 to 5c and one on Rattle are on tinyai.pettll.net (source in `pettll/pettll-net`).
- 2026-12-23: step 5e done (neither hypothesis supported; one 5d comparison replicated) and step 6 command added. 165 tests pass.
- 2026-12-23: step 6b done, 172 tests pass. TOON compared for the first time. Related-work survey added after a lead from the user (Landbase Landmark).
- 2026-12-23: step 7 done, 178 tests pass. The tagger works as an `extract` predictor; the open span model did not meet the rule.
- 2026-12-23: step 7b done. It corrects the advice drawn from step 7 on how many labels are enough.
- 2026-12-23: step 7c done, 188 tests pass. First composition of two predictors; two of three parts of the rule met.
- 2026-12-23: step 7e done, 189 tests pass. Negative result: a larger model is not a better fallback unless it is better on the hard requests.
- 2026-12-25: step 7d done. Pointing holds up on documents with several records.
- 2026-12-26: step 7f done. The 7B model's deficit on receipts does not close with a stricter prompt.
- 2026-12-27: step 8 started at the user's request. enwik8 fetched again from a public GitHub copy (same SHA-256). Plan fixed before training; a smoke run on 0.2% of the training text checked the pipeline on validation only.
- 2026-12-27: step 8 done. Bytes beat bits by 0.35 and base64 by 0.41 bits per byte with the same network; both miss the rule. Base64 came last, against the prediction.
- 2026-12-28: step 9 started. The shell on the user's laptop is a Linux VM without the Neural Engine, so the test runs from the user's Terminal; the network weights and the 799,998-byte test slice are copied into the Mac clone's `results/npu/` (gitignored).
- 2026-12-28: step 9 done. Run by the user in Terminal (`scripts/run_npu_test.sh`) after two launcher fixes; results copied from the Mac. CPU stays the target.
- 2026-12-28: step 10 done. The `Prediction` type can now define `uncertainty`; it is still not built (Step 4 decides when).
- 2026-12-28: step 11 planned and its driver written (`experiments/distillation_benchmark.py`, `locate_values` in `tinyai.tagger`). Checked with a stand-in for the model on development requests only. PENDING: the model file and `llama-cpp-python` on the machine that runs it.
- 2026-12-29: step 11 started. The timing check on the Mac was stopped (not enough memory), so the labelling moves to a Kaggle CPU notebook. Nothing in the test or the pool has been labelled yet. See `docs/research.md`, Step 11.
- 2026-12-29: step 13 (dropping words before a larger model) added to the plan, to start after step 11. Nothing has been run.
- 2026-12-29: item 12, the word-counting safety pre-check was tried in the Mai project and failed its bar. Recorded under the item.
- 2026-12-29: related work on small, fast decisions added (`docs/related-work-fast-decisions.md`) and step 14, a comparison with System Zero, planned. Nothing has been installed or run.
- 2026-12-29: MiniCPM5 added to step 13 as a second reading model. Nothing has been downloaded.
- 2026-12-29: step 11 done, 193 tests pass (with numpy installed). Negative result: labels from the 7B model leave the tagger 7.5 points behind human labels. The Kaggle run took 10.0 hours in one session. Next: step 14, then step 13.
- 2026-12-29: step 14 planned from System Zero's public pages and the Decision Index code. Its 82.1 on CLINC150 is an adjusted macro-F1 with out-of-scope requests, so it was never comparable with our 0.8751. Two related papers added. Nothing installed or run.
- 2026-12-29: step 14 done, 193 tests pass (with numpy installed). The shipped System Zero wins by finding more out-of-scope requests, for which it had about 20 times as many examples; on the other requests the two are level. The confidence definition of step 10 stays. Next: step 13.
- 2026-12-30: the user decided to keep our classifier for people with their own labels and to recommend System Zero for questions it already covers. This departs from the rule of step 14 and is recorded as such.
