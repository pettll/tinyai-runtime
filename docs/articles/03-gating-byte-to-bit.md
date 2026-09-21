---
title: "When should a predictor spend more computation? Gating byte-to-bit refinement"
slug: "03-gating-byte-to-bit"
series: "TinyAI research log"
part: 3
date:
experiment_date: 2026-09-21
status: draft
summary: "A byte-level uncertainty gate decides when to refine and works, but escalating to bits was the wrong target: a cheaper byte mixture beat every bit cascade."
tags: [tinyai, prediction, adaptive-resolution, gating, enwik8, mixing]
commit: "08ff485"
results_file: "results/hierarchical_benchmark-20260921T185858Z.json (gitignored, not published)"
---

# When should a predictor spend more computation? Gating byte-to-bit refinement

**Key finding.** A cheap model's own uncertainty is a usable signal for deciding when to do more work: refining only the bytes the cheap model was unsure about matched "always refine" while refining 29.5 per cent of bytes (3.36 sequential steps per byte instead of 9), and beat it when tuned. But escalating to bit-level prediction was the wrong thing to escalate to on this corpus, because a cheaper mixture of two byte models beat every bit-level cascade.

## Summary

- **Background.** Spending the same computation on every symbol wastes effort on symbols a cheap model already predicts well.
- **Aims.** Can a cheap byte-level prediction decide when to invoke a bit-level prediction?
- **Methods.** Count-based models on held-out enwik8. Byte order-4 is the cheap model, a 16-bit-context bit model the expensive one. Everything tunable was fitted on validation and all figures are on a separate test split.
- **Results.** Byte N=4 alone: 2.5282 bits/byte. Always refining: 2.4521 bits/byte at 9.000 steps/byte. Best entropy gate: 2.4334 bits/byte at 5.597 steps/byte. Byte N=4 mixed with byte N=3: 2.4138 bits/byte at 1.000 step/byte.
- **Conclusions.** The gate works. The byte-to-bit ladder does not pay for its eight extra steps on this corpus with these models.

## Question

Can a predictor run a cheap byte-level prediction first and invoke a bit-level prediction only when the byte-level uncertainty warrants the extra sequential work? The decision this informs is whether adaptive resolution moves the frontier between bits per byte (prediction quality, lower is better) and sequential prediction steps per byte (a model of latency for a machine that cannot run dependent predictions in parallel).

## Background

A predictor here outputs a probability distribution over what comes next. Quality is cross entropy: the average number of bits needed to encode the true next symbol given the assigned probabilities (lower is better; a uniform guess over 256 byte values scores 8.0000 bits/byte).

The previous article in the series compared byte-at-a-time with bit-at-a-time prediction using count-based N-gram models. Two of its results serve as baselines here. A byte model conditioned on the previous 4 bytes (byte N=4) reached 2.5282 bits/byte in 1 sequential step per byte. The best bit-level model, conditioned on the previous 16 bits plus the position of the bit inside its byte (bit+pos N=16), reached 3.3397 bits/byte in 8 sequential steps per byte. The open question was whether the bit model could still help as a second opinion, consulted only when the byte model is unsure.

Adaptive selection and mixing of predictors is an established technique. Prediction by partial matching (PPM), context mixing and variable-order Markov models all combine or select among predictors at run time. This project claims no novelty for the algorithm. The experiment uses them as building blocks to test whether a predictor that chooses its own resolution and cost is useful.

## Method

### Data

- **Corpus:** enwik8, the first 100,000,000 bytes of an English Wikipedia XML dump, from Matt Mahoney's Large Text Compression Benchmark (`http://mattmahoney.net/dc/enwik8.zip`). SHA-256 `2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8`. The checksum was recorded on first download (trust on first use), the source is served over plain HTTP, and an independent cross-check is **PENDING**.
- **Licence:** Wikipedia text is published under CC BY-SA 3.0 and GFDL. The corpus is never committed to the repository and is not redistributed here.
- **Slice:** bytes 1,000,000 to 9,000,000 (8,000,000 bytes).
- **Split (contiguous, disjoint):** train bytes 1,000,000 to 7,400,000; validation bytes 7,400,000 to 8,200,000; test bytes 8,200,000 to 9,000,000.
- **Alignment:** every evaluated byte must have both a full 4-byte context and a full 16-bit context, so evaluation starts at byte 4 of each split. That gives 799,996 evaluated bytes on validation and 799,996 on test.

### Models and definitions

**Cheap model.** A count-based byte model with a 4-byte context (byte N=4), additive smoothing with alpha 0.01, and a fall-back to the overall byte frequencies for unseen contexts. It stores 17.84 MB of state in 293,070 contexts and takes **1** sequential step per byte.

**Expensive model.** A count-based bit model with a 16-bit context plus the position of the bit inside its byte, alpha 0.5, same fall-back. It stores 4.35 MB of state in 94,163 contexts and takes **8** sequential steps per byte.

**The chain-rule point.** A byte distribution already contains exact bit probabilities. Write each byte as 8 bits, most significant first. Bytes sharing a bit prefix form a contiguous block of the 256 values, so the probability that the next bit is 1, given the prefix, is the mass of the block continuing with 1 divided by the mass of the whole block:

```text
P(bit_i = b | b_0 .. b_(i-1), ctx) = mass(prefix + b) / mass(prefix)
```

Multiplying the eight bit probabilities back together returns exactly the byte probability, so re-expressing a byte model at bit resolution adds no information. Refining with bits can only help if the bit model brings **different** information, which is why the experiment mixes two different models: the bit model sees 16 previous bits and the position inside the byte, neither of which the order-4 byte model sees in that form.

**Per-bit linear interpolation.** For each of the 8 bits of a byte, the refined predictor combines the byte model's implied bit probability with the bit model's probability using one global weight `w`:

```text
Q(bit_i = 1 | prefix, ctx) = (1 - w) * P_byte(bit_i = 1 | prefix, ctx)
                             + w * P_bit(bit_i = 1 | 16 previous bits, i)

Q(byte | ctx) = product over i of Q(bit_i | prefix, ctx)
```

**Why the result is a valid probability distribution.** Each factor is a convex combination of two probabilities of a two-outcome event, so it lies between 0 and 1 and its two outcomes sum to 1. Multiplying eight such factors down the complete binary tree of depth 8 gives each of the 256 leaves a non-negative mass, and the masses sum to 1. So `Q` is a proper byte distribution for every `w` between 0 and 1: `w = 0` recovers the byte model and `w = 1` replaces it with the bit model. The project's tests check normalisation by enumeration, both endpoints, and that the fast path (which walks only the true byte's branch) agrees with the full 256-value computation.

**The gates.** A gate decides, byte by byte, whether to refine (spend the 8 extra steps and mix) or keep the byte model's answer. Every gate signal is computed from the byte model's distribution alone, before the true byte is revealed. Three were tested: an **entropy gate** (refine when the byte distribution is spread out), a **top-probability (confidence) gate** (refine when the most likely byte has low probability), and a **benefit gate** (bin the entropy signal, estimate on validation how much refining gains per bin, and refine a bin only if the gain exceeds a price in bits per extra sequential step). Thresholds are quantiles (`q`) of the signal on validation.

**The oracle.** One variant reads the true byte and refines exactly when that lowers the cost of the byte. It is not deployable. Its choices must be told to the decoder, and that flag costs bits (the empirical entropy of the refine flag), so the oracle is reported twice: **without** the cost of signalling (flattering) and **with** it (the only figure comparable with deployable variants).

**The ablation.** To separate "the bit level carries different information" from "mixing two models helps", the bit model is replaced by byte order 3 (byte N=3) under the same per-bit rule, with `w` chosen on validation the same way.

**Cost measures.** `steps/B` is mean sequential prediction steps per byte: 1 for an unrefined byte, 1 + 8 = 9 for a refined one. `CPU s/MB` is measured CPU time (not wall-clock), composed from measured components of the vectorised chunked path (byte path 0.446 s/MB, gate signals 0.846 s/MB, refinement 1.618 s/MB) as byte path, plus gate (gated variants only), plus refined fraction times refinement.

### Selection discipline

Everything tunable was fitted on the **validation** split only: the smoothing alpha (grid 0.001 to 1.0), the mixing weight `w` (grid 0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0), every gate threshold (quantiles of the validation gate signal), and the benefit-gate bins with their estimated gains. All figures below are on the **test** split, which influenced no choice.

Two named rules pick an operating point for a gate, and both use validation only:

- **Validation minimum** ("best on validation" in the tables): the threshold with the lowest validation bits per byte.
- **Budget rule:** the smallest refine rate that keeps 90 per cent of the validation gain. In the printed results this is the entropy gate at q = 0.21, which refines 22.3 per cent of test bytes and retains 85 per cent of the gain on test.

Validation selected **w = 0.1** for the bit cascade. Validation bits/byte at each weight:

| w | 0 | 0.05 | 0.1 | 0.2 | 0.5 | 1.0 |
| --- | --- | --- | --- | --- | --- | --- |
| Validation (bits/byte) | 2.4506 | 2.3953 | **2.3861** | 2.4030 | 2.5851 | 3.2986 |

### Environment

Apple M3, 8 cores, 16 GiB RAM, macOS 26.6 arm64, Python 3.14.3, numpy 2.5.3, tinyai 0.1.0, base commit `8879658` with the Step 2 sources uncommitted at the time (they were committed as `08ff485`). Seed 20250921 (used only to sample positions for the single-call latency measurement; models and evaluation are deterministic). Single run, single machine. The driver first reproduced the previous article's baselines exactly (2.5282 and 3.3397 bits/byte, to four decimal places).

## Results

All figures are on the test split of 799,996 bytes. Raw numbers are in `results/hierarchical_benchmark-20260921T185858Z.json` (gitignored, not published). The table below is a readable subset of the same curves. The full 15-point sweeps for both gates and the seven benefit-gate prices are in the raw file.

| variant | bits/byte | bits/bit | refined (fraction of bytes) | steps/B | CPU s/MB | model size (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| 1. byte N=4 alone | **2.5282** | 0.3160 | 0.000 | 1.000 | 0.45 | 17.84 |
| 2. bit+pos N=16 alone | **3.3397** | 0.4175 | 1.000 | 8.000 | not isolated | 4.35 |
| 3. always refine (w = 0.1) | **2.4521** | 0.3065 | 1.000 | 9.000 | 2.06 | 22.19 |
| 4. entropy gate, q = 0.07 | 2.4901 | 0.3113 | 0.077 | 1.617 | 1.42 | 22.19 |
| 4. entropy gate, q = 0.14 | 2.4751 | 0.3094 | 0.150 | 2.201 | 1.53 | 22.19 |
| 4. entropy gate, q = 0.21 | 2.4638 | 0.3080 | 0.223 | 2.787 | 1.65 | 22.19 |
| 4. entropy gate, q = 0.29 | 2.4514 | 0.3064 | 0.295 | 3.359 | 1.77 | 22.19 |
| 4. entropy gate, q = 0.57 (best on validation) | **2.4334** | 0.3042 | 0.575 | 5.597 | 2.22 | 22.19 |
| 5. confidence gate, q = 0.21 | 2.4817 | 0.3102 | 0.220 | 2.756 | 1.65 | 22.19 |
| 5. confidence gate, q = 0.29 | 2.4665 | 0.3083 | 0.292 | 3.333 | 1.76 | 22.19 |
| 5. confidence gate, q = 0.57 | 2.4407 | 0.3051 | 0.576 | 5.604 | 2.22 | 22.19 |
| 5. confidence gate, q = 0.71 (best on validation) | 2.4369 | 0.3046 | 0.716 | 6.729 | 2.45 | 22.19 |
| 6. benefit gate, price 0.05 bits/step | 2.4882 | 0.3110 | 0.090 | 1.722 | 1.44 | 22.19 |
| 6. benefit gate, price 0.02 bits/step | 2.4628 | 0.3079 | 0.219 | 2.748 | 1.65 | 22.19 |
| 6. benefit gate, price 0.01 bits/step | 2.4456 | 0.3057 | 0.342 | 3.736 | 1.84 | 22.19 |
| 6. benefit gate, price 0.005 bits/step | 2.4376 | 0.3047 | 0.464 | 4.710 | 2.04 | 22.19 |
| 6. benefit gate, price 0.0005 bits/step | 2.4335 | 0.3042 | 0.588 | 5.702 | 2.24 | 22.19 |
| 7. oracle gate (not deployable) | **2.3671** | 0.2959 | 0.302 | 3.412 | 0.93 | 22.19 |
| 7b. oracle + cost of signalling the flag | **3.2502** | 0.4063 | 0.302 | 3.412 | 0.93 | 22.19 |
| 8. ablation: byte N=4 mixed with byte N=3 (w = 0.3) | **2.4138** | 0.3017 | n/a | 1.000 | 2.26 or more | 24.40 |

Rows 1 and 2 are the baselines, row 3 refines every byte, rows 4 to 6 are the three gates, row 7 is the oracle without the cost of its flag, row 7b the same oracle with it, and row 8 the ablation. Bold marks the reference points discussed below.

**Memory.** Peak resident set size (RSS) for the whole driver process was **0.937 GB**, against 2.33 GB in the previous article's benchmark, a 60 per cent reduction, obtained by counting the bit model in 500,000-byte chunks with int32 context ids into a dense bincount accumulator and by chunking the held-out pass at 16,384 bytes. Peak RSS is a monotonic high-water mark for the whole run. It rose from 0.40 GB after both models were fitted to 0.94 GB during the held-out passes, where the remaining cost is the driver's own per-byte arrays, not the models. Model state for the cascade is 22.19 MB.

**Single-call latency** (pure-Python lookup, 300 warm calls, seed 20250921): byte-only 37.8 us per byte warm (87.6 us cold); refined 72.5 us per byte warm (97.8 us cold). The refined path is about 1.9 times the byte-only path, not 9 times, because the eight bit lookups are each much cheaper than one 256-value byte lookup.

### Observations

**Always refining gives a small gain.** Always-refine reached 2.4521 bits/byte against 2.5282 bits/byte for byte N=4 alone, a gain of 2.5282 - 2.4521 = 0.0761 bits/byte (3.0 per cent relative). It costs 9 sequential steps per byte instead of 1, and 2.06 CPU s/MB against 0.45 CPU s/MB (4.6 times).

**A gated point reaches most of that gain with less sequential work.** The entropy gate reached:

- 50 per cent of the always-refine gain (2.4901 bits/byte) by refining 7.7 per cent of bytes, at 1.62 steps/byte
- 85 per cent of the gain (2.4638 bits/byte) by refining 22.3 per cent of bytes, at 2.79 steps/byte
- 100 per cent of the gain (2.4514 bits/byte, marginally better than always-refine) by refining 29.5 per cent of bytes, at 3.36 steps/byte

**Past that point the gated cascade overtakes always-refine.** The best entropy-gate point chosen on validation refined 57.5 per cent of bytes at 5.60 steps/byte and reached 2.4334 bits/byte, which is 2.4521 - 2.4334 = 0.0187 bits/byte better than refining everything.

**Entropy beat top probability at every matched amount of work.**

| refined (approx.) | entropy gate (bits/byte) | confidence gate (bits/byte) |
| --- | --- | --- |
| 22 per cent | 2.4638 | 2.4817 |
| 29 per cent | 2.4514 | 2.4665 |
| 50 per cent | 2.4358 | 2.4453 |
| own validation-chosen best | 2.4334 | 2.4369 |

The margin is between 0.004 and 0.018 bits/byte and never inverted. The 50 per cent row is quoted as the notebook records it and is not in the table above. The benefit gate was about level with the entropy gate (2.4628 bits/byte at 21.9 per cent refined against 2.4638 bits/byte at 22.3 per cent) and offers a more interpretable control.

**The oracle, without and with the cost of its flag.** Without signalling, the oracle reached 2.3671 bits/byte (a gain of 2.5282 - 2.3671 = 0.1611 bits/byte over byte-only) refining 30.2 per cent of bytes. The best practical gate gained 2.5282 - 2.4334 = 0.0948 bits/byte, which is 58.8 per cent of the oracle's gain. Telling a decoder which branch was taken costs the empirical entropy of the refine flag, 0.8831 bits/byte at a 30.2 per cent refine rate. With that cost included the oracle reached 3.2502 bits/byte, which is worse than the byte model alone by 0.72 bits/byte.

**The ablation beat every bit cascade.** Mixing byte N=4 with byte N=3 (w = 0.3, chosen on validation) reached 2.4138 bits/byte at 1 sequential step per byte. That is better than always refining with the bit model (2.4521 bits/byte at 9 steps/byte) and better than the best gated bit cascade (2.4334 bits/byte at 5.60 steps/byte, a difference of 2.4334 - 2.4138 = 0.0196 bits/byte). Against byte N=4 alone the ablation gained 2.5282 - 2.4138 = 0.1144 bits/byte, compared with 0.0761 bits/byte for always refining with the bit model.

## Discussion

**The gate is a real mechanism.** The entropy gate matching always-refine at 29.5 per cent of bytes refined, and beating it beyond that, is the interesting result. Refining a byte the cheap model was confident about made the prediction worse, so the gate is not only a way of saving work. One plausible reading is that the global weight `w` dilutes a confident, correct byte prediction with the bit model's weaker opinion, and the gate stays out of those cases. This is an interpretation: the experiment did not isolate the mechanism. That the cheap model's own entropy suffices means no separate uncertainty estimator was needed. Entropy's small but consistent edge over top probability suggests the shape of the whole distribution carries information the single largest probability discards. That was not tested.

**The oracle is a diagnostic, not a target.** The gap between the oracle (2.3671 bits/byte) and the best practical gate (2.4334 bits/byte) looks like headroom, but once signalling is charged (3.2502 bits/byte) the oracle is worse than not refining. The headroom is not available to a decoder that must be told what was done.

**The bit level was the wrong escalation target.** By the chain-rule point, a bit model can only help through information the byte model lacks. The ablation swapped in a second byte model and gained more, at one step instead of nine. The gain tracks the standalone quality of the second model (byte N=3 alone reached 2.6849 bits/byte in the previous article, bit+pos N=16 alone 3.3397 bits/byte) rather than its representation. On this corpus, with these count-based models, the bit level is not where the extra information is. That is narrower than "bit-level information is worthless": one bit model, one mixing rule, and an ablation mixture that was not itself gated (so its own frontier is unmeasured).

**Relation to established techniques.** Mixing predictors of different orders is what PPM and context mixing do, so the finding that a byte-order mixture beats a byte-to-bit cascade is unsurprising in hindsight, and the project claims no novelty for it. What the project is after is whether such techniques can sit behind one predictor interface that chooses its own resolution and cost. On that narrower question the gate result is positive evidence.

## Limitations

- **Corpus.** enwik8 is Wikipedia XML markup, not clean prose. Repeated tag vocabulary inflates the predictability of both representations and favours byte models, which can key on whole markup symbols.
- **Single run.** One contiguous test slice, one machine, no repeats, no error bars on any timing. Small differences, such as the 0.004 bits/byte end of the entropy-versus-confidence margin, have no measured uncertainty.
- **Model class.** Count-based models only. A model with parameter sharing could use a bit context very differently from a lookup table. These numbers bound what counting extracts, not what is extractable.
- **Mixing rule.** Linear interpolation in probability space with one global weight is the only rule tested. Logarithmic (geometric) mixing, per-context weights, or a weight that depends on the gate signal were not tried and could change the picture, most likely in favour of both cascades.
- **Steps are not time.** Sequential steps per byte model latency on a machine that cannot parallelise dependent predictions. The measured CPU times disagree with it: the refined path is 9 times the steps but 1.9 times the single-call latency and 4.6 times the vectorised CPU time.
- **Gate cost.** The gate cost of 0.846 CPU s/MB covers both gate signals, timed together. A deployment needs only one and would pay less, but that was not measured separately. It is still larger than the byte prediction itself (0.446 s/MB): a 256-value entropy is not free.
- **Cost correction (added after a later experiment).** The byte-model figure of 0.446 s/MB in this article came from a dense path that builds the full 256-value distribution. The next experiment measured a per-symbol path, which needs only the probability of the observed byte, at 0.069 s/MB, which is 6.4 times cheaper. The bits-per-byte results and the conclusions here are unchanged, and the finding that the gate signal costs more than the prediction is, if anything, stronger. But the byte model's CPU cost in the frontier table is an overstatement of what a byte prediction needs, and the CPU column should be read as the cost of the dense path.
- **CPU time not isolated for some rows.** Not isolated for the bit model alone (row 2). For the ablation (row 8), 2.26 s/MB is a lower bound, because deriving the byte model's own bit probabilities is shared with the refinement path and was timed in that bucket.
- **The oracle reads the target.** Only its figure with the cost of signalling is comparable with deployable variants.
- **Verification.** Numbers were copied from the project's lab notebook and mechanically checked against it (every figure, table row and derived difference, with working shown). A separate rerun of the benchmark reproduced the headline figures. This article was not compared line by line with the raw result file, which is not published.

## Conclusion

The gating mechanism works. Uncertainty from a cheap model is a usable signal: at 29.5 per cent of bytes refined (3.36 steps/byte instead of 9) the entropy gate matched always-refine, and beyond that it beat it, reaching 2.4334 bits/byte at 5.60 steps/byte. Entropy beat top probability at every matched refine rate.

The byte-to-bit ladder does not work on this corpus. Always refining bought only 0.0761 bits/byte (3.0 per cent), while mixing byte N=4 with a cheaper byte N=3 model under the identical rule bought 0.1144 bits/byte at one sequential step per byte. Bit-level refinement is not worth its eight extra steps on enwik8 with count-based models.

Recommended next step: keep the gate and change what it escalates to, namely a gated mixture over byte models of different orders, measuring whether the gate pays for the larger lookups and their memory on the same split. Revisit bit-level refinement only if a bit model appears that is competitive on its own, and examine the mixing rule (linear, one global weight), the least justified choice in this design.

## Reproducing this

Set up the environment (from the project README), fetch the corpus, and run the benchmark:

```text
git checkout 08ff485
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,experiments]"
python scripts/fetch_corpus.py
python experiments/hierarchical_benchmark.py
```

Corpus checksum: `2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8`. Seed: `20250921`. Result file: `results/hierarchical_benchmark-20260921T185858Z.json`.

**NOTE.** The experiment ran on base commit `8879658` with the Step 2 sources uncommitted. The driver `experiments/hierarchical_benchmark.py` and `src/tinyai/hierarchy.py` were first committed in `08ff485`, so that is the commit to check out. A rerun writes a new timestamped result file and has not been done for this article.

## Timeline

Step 2 was defined on 2026-09-21 (`8879658`, 19:50) and the benchmark and results were committed the same day (`08ff485`, `7c18956`, 20:04), all times UTC+01:00. The experiment was run on 21 September 2026. The publication date is empty while this is a draft.

**Previous:** `02-bits-versus-bytes` | **Next:** `04-adaptive-model-resolution` (not yet written) | **All:** `docs/timeline.md`
