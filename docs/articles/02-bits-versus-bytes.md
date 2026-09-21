---
title: "Bits versus bytes: what counting extracts from text"
slug: "02-bits-versus-bytes"
series: "TinyAI research log"
part: 2
date:
experiment_date: 2026-09-21
status: draft
summary: "On held-out Wikipedia XML, byte-level N-gram counting beats every bit-level context tried, and costs one prediction step per byte instead of eight."
tags: [tinyai, prediction, n-gram, bits, bytes, cross-entropy, enwik8]
commit: "9e333dc"
results_file: "results/ngram_benchmark-20260921T183742Z.json (gitignored, not published)"
---

# Bits versus bytes: what counting extracts from text

**Key finding.** On this evidence a flat bit-level predictor is not promising. Simply counting what came before, a model that looks at whole bytes predicts held-out text better than any bit-level model we tried, and it needs one prediction step per byte instead of eight. The best byte model reached 2.5282 bits/byte, which beats zlib level 9 (2.9951 bits/byte) as a reference point but not lzma preset 9 (2.4406 bits/byte).

## Summary

- **Background.** The TinyAI project asks whether the representation a predictor works on (bit, byte, token and so on) should be a choice rather than a fixed assumption. The lowest digital representation is the bit, so it is the natural first thing to test.
- **Aims.** To measure how much exploitable statistical structure bit-level context gives compared with byte-level context on held-out data, and what it costs in sequential prediction steps, latency and memory.
- **Methods.** Count-based N-gram models with additive smoothing were trained on 6,400,000 bytes of the English Wikipedia XML dump (enwik8) and evaluated on a disjoint 800,000-byte test slice. The smoothing constant alpha was chosen on a separate validation slice only.
- **Results.** Byte order 4 reached 2.5282 bits/byte. The best bit model (bit+pos, N = 16) reached 3.3397 bits/byte. Bit position within the byte was worth more than four bits of history.
- **Conclusions.** At the counting level, bit context exposes less structure per unit of memory and time than byte context. These numbers bound what counting extracts, not what any model could extract.

## Question

How much exploitable statistical structure does bit-level context give compared with byte-level context, on held-out data, and at what cost in sequential prediction steps, latency and memory? The answer decides whether a flat bit-level predictor is a promising direction for the project or whether the next experiments should start from bytes.

## Background

A predictor reads a sequence of symbols and outputs a probability for the next one. If it predicts well, the sequence can be described with fewer bits, which is why prediction and compression are closely related. This article uses that link only as a measuring stick.

The quantity we report is **cross entropy**. For each symbol in the test data, take the probability the model gave to the symbol that actually occurred, take the base-2 logarithm and negate it, then average over all symbols:

```text
H = -1/N * sum(log2(P(correct symbol)))
```

A model that is certain and right pays about 0 bits for that symbol. A model that gave the right symbol a probability of one half pays 1 bit. Lower is better, and the result can be read as the average number of bits the model would need per symbol.

The unit depends on what counts as a symbol:

- **bits/bit** is the cost per predicted binary digit. A random guesser on balanced bits scores 1.0000 bits/bit. Anything below that means the model captured some structure.
- **bits/byte** is the cost per byte of text, that is, per eight binary digits. A random guesser over 256 possible byte values scores 8.0000 bits/byte.

The two are the same measurement on different denominators. A byte model predicts a whole byte at once, so its cost per byte is measured directly, and its bits/bit figure is that divided by eight (2.5282 / 8 = 0.31603, reported as 0.3160). A bit model predicts eight times per byte, and its bits/byte figure is the total over those eight predictions. Only cross entropy in bits/byte lets a bit model and a byte model be compared directly. Accuracy (how often the top guess is right) is reported too, but a bit guess has two options and a byte guess has 256, so accuracies are not comparable across representations.

The models here are **N-gram** models, which are lookup tables of counts. To predict the next symbol, the model looks at the previous N symbols (the context), finds how often each possible next symbol followed that context in the training data, and turns the counts into probabilities. A bit model with N = 4 looks at the previous four bits. A byte model with N = 4 looks at the previous four bytes, which is 32 bits of history. N-gram counting is an established technique and is not novel here. It is used because it is the simplest predictor that involves no learning beyond counting, which makes it a clean baseline.

## Method

### Data

The dataset is enwik8: the first 100,000,000 bytes of an English Wikipedia XML dump, taken from Matt Mahoney's Large Text Compression Benchmark (`http://mattmahoney.net/dc/enwik8.zip`). It is 100,000,000 bytes exactly, with SHA-256 checksum `2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8`.

- **Licence.** Wikipedia text is published under CC BY-SA 3.0 and GFDL licences (Wikipedia's dual-licensing scheme). The dump includes the XML markup and Wikipedia's specific formatting. The corpus is never committed to the repository or reproduced here.
- **Checksum provenance.** The SHA-256 was recorded from the first download (trust on first use). The source is served over plain HTTP, so the checksum is the integrity check. **PENDING:** cross-check against an independently published value.
- **Content.** The file is raw XML with tags, references and metadata, not clean prose.

**Slice.** Bytes 1,000,000 to 9,000,000, which is 8,000,000 bytes. The offset skips the XML header and the siteinfo block at the start of the dump, which are not representative of the body. The slice is large enough to populate order-3 and order-4 byte contexts and small enough to run in a few seconds.

**Split (contiguous, frozen).**

| Split | Byte range (start to end) | Size (bytes) |
| --- | --- | --- |
| train | 1,000,000 to 7,400,000 | 6,400,000 |
| validation | 7,400,000 to 8,200,000 | 800,000 |
| test | 8,200,000 to 9,000,000 | 800,000 |

The three ranges are disjoint. Each slice is treated as standalone, so the first N symbols of a slice (which have no full context) are not evaluated, and no held-out symbol borrows context from the training slice. The test slice is 800,000 bytes, which is 6,400,000 bits.

### Models and definitions

All models are count-based N-gram models (`tinyai.ngram.ConditionalCounts`). Bits are ordered most significant first.

- **byte, N.** The context is the previous N bytes. The model predicts one of 256 byte values in a single step, so it takes 1 sequential prediction step per byte. Orders 0 to 5 were run.
- **bit, N.** The context is the previous N bits, ignoring byte boundaries. The model predicts one bit at a time, so it takes 8 sequential prediction steps per byte. Orders 0, 1, 2, 4, 8 and 16 were run.
- **bit+pos, N.** The same as bit, but the context also includes the position of the predicted bit within its byte (its index mod 8). This variant exists because a plain bit context with N below 8 cannot know where it sits inside a byte. Without the position, the model does not even know which bit of the byte it is predicting, so the comparison against bytes would be unfair to the bit side.
- **Additive smoothing.** Counts are turned into probabilities by adding a constant alpha to every possible outcome (Lidstone smoothing). alpha = 1 is Laplace smoothing and alpha = 0.5 is the Krichevsky-Trofimov estimator. The grid searched was {0.001, 0.01, 0.05, 0.1, 0.5, 1.0}, which is wider than those two classic values because large alphabets with sparse counts need a smaller alpha, as the selected values confirm.
- **Unseen contexts.** If a context never occurred in training, the model falls back to the smoothed order-0 (unigram) distribution. These cases are counted explicitly and reported as "unseen contexts".
- **Random baseline.** 1.0000 bits/bit and 8.0000 bits/byte.

### Selection discipline

Alpha was chosen separately for each model, from the grid above, by lowest cross entropy on the **validation** split only. The tables below report the test split. The notebook records that alpha selection used validation only. It does not record a separate count of how many times the test split was evaluated, so we do not claim a single test evaluation.

### Environment

| Item | Value |
| --- | --- |
| Hardware | Apple M3, 8 cores, 16 GiB RAM |
| Operating system | macOS 26.6 arm64 |
| Python | 3.14.3 |
| numpy | 2.5.3 |
| tinyai | 0.1.0 |
| Base commit at run time | `53d2729`, with the benchmark sources uncommitted at the time (committed as `9e333dc`) |
| Seed | 20250921 |

The seed is used only for sampling contexts in the latency measurement. The models themselves are deterministic. The run was a single run on a single machine.

## Results

The raw numbers live in `results/ngram_benchmark-20260921T183742Z.json` (gitignored, so not published), produced by `experiments/ngram_benchmark.py`. All values below are on the test split of 800,000 bytes (6,400,000 bits). The best byte result is in bold.

### Quality

| model | N | alpha | bits/bit | bits/byte | accuracy (top-1) | unseen contexts (%) | steps/byte |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random | - | - | 1.0000 | 8.0000 | - | - | - |
| byte | 0 | 0.001 | 0.6414 | 5.1311 | 0.1401 | 0.000 | 1 |
| byte | 1 | 0.05 | 0.4820 | 3.8562 | 0.2546 | 0.000 | 1 |
| byte | 2 | 0.01 | 0.3913 | 3.1307 | 0.3759 | 0.048 | 1 |
| byte | 3 | 0.01 | 0.3356 | 2.6849 | 0.4798 | 0.636 | 1 |
| byte | 4 | 0.01 | **0.3160** | **2.5282** | 0.5464 | 3.145 | 1 |
| byte | 5 | 0.01 | 0.3267 | 2.6139 | 0.5642 | 8.696 | 1 |
| bit | 0 | 0.001 | 0.9957 | 7.9658 | 0.5386 | 0.000 | 8 |
| bit | 1 | 0.001 | 0.9943 | 7.9545 | 0.5386 | 0.000 | 8 |
| bit | 2 | 0.001 | 0.9782 | 7.8259 | 0.5554 | 0.000 | 8 |
| bit | 4 | 1.0 | 0.9555 | 7.6441 | 0.5901 | 0.000 | 8 |
| bit | 8 | 1.0 | 0.7261 | 5.8092 | 0.7460 | 0.000 | 8 |
| bit | 16 | 0.5 | 0.4533 | 3.6264 | 0.8498 | 0.010 | 8 |
| bit+pos | 0 | 1.0 | 0.7768 | 6.2140 | 0.6979 | 0.000 | 8 |
| bit+pos | 1 | 1.0 | 0.7676 | 6.1411 | 0.7109 | 0.000 | 8 |
| bit+pos | 2 | 1.0 | 0.7481 | 5.9848 | 0.7253 | 0.000 | 8 |
| bit+pos | 4 | 0.001 | 0.6794 | 5.4350 | 0.7642 | 0.000 | 8 |
| bit+pos | 8 | 0.1 | 0.5492 | 4.3934 | 0.8107 | 0.000 | 8 |
| bit+pos | 16 | 0.5 | 0.4175 | 3.3397 | 0.8594 | 0.053 | 8 |

Accuracy is top-1 per predicted symbol. Bit accuracy (out of 2 symbols) and byte accuracy (out of 256) are not comparable with each other. Cross entropy is.

### Compressor reference

On the same 800,000-byte test slice, **zlib level 9 reaches 2.9951 bits/byte** and **lzma preset 9 reaches 2.4406 bits/byte**.

**NOTE:** this is a reference point, not a like-for-like comparison. Both compressors adapt to the test slice itself, code whole blocks rather than one symbol at a time, and were not fitted on a disjoint training slice. They are included only to show that the order-4 byte model (2.5282 bits/byte) lands in the same region as general-purpose compression.

### Resources

Training is a single vectorised counting pass over 6,400,000 bytes (51,200,000 bits). Warm latency is the mean of 1,000 single-context calls through the pure-Python lookup path. Cold latency is the first such call after fitting. Batch throughput is the vectorised held-out evaluation, converted to bytes per second so that bit and byte models can be compared. Only the orders the notebook measured for resources are listed.

| model | N | model size (MB) | stored contexts | stored counts | train (s) | cold (us/step) | warm (us/step) | warm (us/byte) | batch (MB/s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| byte | 0 | 0.01 | 1 | 200 | 0.08 | 73.5 | 41.43 | 41.4 | 66.2 |
| byte | 1 | 0.18 | 200 | 10,510 | 0.08 | 40.8 | 28.25 | 28.3 | 44.0 |
| byte | 2 | 1.50 | 10,510 | 77,759 | 0.10 | 32.3 | 23.89 | 23.9 | 35.4 |
| byte | 3 | 6.56 | 77,759 | 293,070 | 0.13 | 36.7 | 21.41 | 21.4 | 30.2 |
| byte | 4 | 17.84 | 293,070 | 675,283 | 0.16 | 42.9 | 20.96 | 21.0 | 21.8 |
| byte | 5 | 35.30 | 675,283 | 1,193,023 | 0.21 | 33.3 | 18.57 | 18.6 | 18.7 |
| bit | 8 | 0.01 | 256 | 512 | 0.84 | 26.5 | 3.09 | 24.7 | 6.0 |
| bit | 16 | 2.57 | 50,957 | 84,240 | 0.97 | 18.0 | 3.51 | 28.1 | 3.8 |
| bit+pos | 8 | 0.10 | 1,813 | 3,429 | 0.79 | 16.9 | 3.14 | 25.1 | 5.2 |
| bit+pos | 16 | 4.35 | 94,163 | 130,399 | 1.08 | 23.3 | 3.66 | 29.3 | 3.2 |

Model size is the state actually stored by the numpy backend (sorted key and count arrays). It is not a serialised file size and it excludes Python object overhead.

**Peak-RSS caveat.** Peak resident memory for the whole process was 2.33 GB. That figure is dominated by the driver's temporary int64 context arrays for the 51,200,000-bit training stream, not by the models: the largest model state measured is 35.30 MB (byte order 5) and 4.35 MB (bit+pos order 16). Peak RSS from `getrusage` is a monotonic high-water mark, so the per-model increments in the raw JSON are lower bounds, not per-model working sets. A streaming implementation would cut the process peak substantially. The notebook does not treat this as a research finding.

### Observations

**Bit context alone is weak until it spans a whole byte.** Bit orders 1, 2 and 4 gain 0.006, 0.022 and 0.045 bits/bit against the random baseline of 1.0000 bits/bit. The order-0 bit-frequency baseline is 0.9957 bits/bit, a small gain that comes from the bit stream being slightly unbalanced.

**Position within the byte matters.** The bit+pos model at N = 0 has only 8 contexts (position alone) and reaches 6.2140 bits/byte. That is better than a plain 4-bit context (7.6441 bits/byte) and close to a plain 8-bit context (5.8092 bits/byte). The position feature helps at every order tested, and the gap narrows as N grows.

**Byte context wins at comparable memory.** The best bit model, bit+pos at N = 16 (two bytes of history), reached 3.3397 bits/byte with 4.35 MB of state. The byte model at N = 2 reached 3.1307 bits/byte with 1.50 MB. Byte orders 3 and 4 reached 2.6849 and 2.5282 bits/byte.

**Byte models saturate at order 4.** Byte order 5 is worse on test (2.6139 bits/byte) than order 4, with 8.696 % of test contexts unseen in training.

**The cost of the bit representation is eight sequential steps per byte.** Per single call the bit model is cheaper: 3.09 us/step for bit N = 8 and 3.66 us/step for bit+pos N = 16, against 20.96 us/step for byte order 4. Per byte, the single-call latencies are similar: 29.3 us/byte for bit+pos N = 16 against 21.0 us/byte for byte order 4. In the vectorised batch path the byte models are faster: 21.8 MB/s for byte order 4 against 3.2 MB/s for bit+pos order 16 (21.8 / 3.2 = 6.8, roughly seven times).

**No sign of leakage.** Train, validation and test are disjoint ranges. Accuracy and cross entropy degrade smoothly with order, and the model that memorises most (byte order 5) is the one that gets worse on test.

## Discussion

The results do not depend on a subtle reading. Where a bit model and a byte model have comparable history and comparable memory, the byte model wins on cross entropy, and it does so while making one prediction per byte rather than eight. Comparing the best bit model (3.3397 bits/byte, 4.35 MB) with the order-2 byte model (3.1307 bits/byte, 1.50 MB) shows that even two bytes of bit-level history, with position, does not reach a plain byte model that stores less. The notebook adds that the byte order-2 model trains in about a tenth of the time (0.10 s against 1.08 s) and evaluates about eleven times faster per byte in the batch path (35.4 MB/s against 3.2 MB/s, roughly 11).

The position result is the most useful surprise. A bit context that knows where it sits in the byte, with no history at all, beats a four-bit context that does not. One reading is that a large share of what a bit model must learn first is the byte structure itself, for example that the top bit of an ASCII byte is almost always 0. This is an interpretation. The experiment does not isolate that mechanism. It does support the narrower statement that any future bit-level model should condition on the position within the byte, and that a comparison which omits it understates the bit side badly.

The order-5 result is a data-sparsity effect, not a property of byte representation. With more training data, order 5 would be expected to improve. That expectation is an assumption. It was not tested here.

The compressor reference is easily over-read. The best byte model (2.5282 bits/byte) is better than zlib level 9 (2.9951 bits/byte) and worse than lzma preset 9 (2.4406 bits/byte). The gap to lzma is 2.5282 - 2.4406 = 0.0876 bits/byte, which the notebook rounds to "about 0.09 bits/byte". Because the compressors were run on the test slice itself and the N-gram models were trained on a disjoint slice, this shows only that a counting model with a fitted alpha lands in the same region as general-purpose compression. It does not show that the N-gram model is "better than zlib" in any deployable sense.

In terms of the project's hypothesis, the result is a negative one for the flat bit-level predictor and it is a first-class finding. It does not say that bits are useless. It says that a lookup table over bits extracts less than a lookup table over bytes at the same memory and time, and that the byte level is the better place to start.

## Limitations

- These are held-out numbers on one contiguous test slice of one corpus, from a single run on a single machine. Timings were not repeated and have no error bars.
- enwik8 is Wikipedia XML markup, not clean prose. Tag structure and the repeated markup vocabulary inflate the predictability of both representations and probably favour the byte models, which can key on whole markup symbols.
- The comparison is between two count-based N-gram models, not between the representations in general. A model class with parameter sharing (a neural predictor) can use a bit context very differently from a lookup table. These numbers bound what **counting** extracts, not what is extractable.
- Additive smoothing with a single alpha and a one-step unigram fallback is the simplest defensible choice. Interpolated or backed-off estimators (Kneser-Ney, context mixing) would improve both sides, most of all the sparse high-order models. The ranking of bit against byte at equal history length is unlikely to invert, because both sides would gain. This is a judgement, not a measurement.
- Model size is the state stored by the numpy backend, not a serialised file, and excludes Python object overhead.
- Peak RSS is a process-wide high-water mark dominated by the driver's temporary arrays (see the caveat above), so it says little about the models.
- The bit models with small N cannot beat bytes trivially, and this is structural rather than an artefact: an N-bit context with N below 8 sees less information than one byte of history, and before the position feature it does not know which bit it is predicting.
- The checksum was recorded on first download and is not yet cross-checked against an independently published value. **PENDING.**
- **Verification.** Numbers were copied from the project's lab notebook and mechanically checked against it (every figure, table row and derived value, with working shown). A separate rerun of the benchmark reproduced every bits-per-byte figure in the quality table to four decimal places. Timings were not compared, and this article was not compared line by line with the raw result file, which is not published.

## Conclusion

At the count-based baseline level, bit-level context exposes less exploitable structure per unit of memory and per unit of time than byte-level context, and it costs eight sequential prediction steps per byte instead of one. On this evidence a flat bit-level predictor is not the promising direction.

Two findings carry forward. First, the position-within-byte feature is cheap and clearly useful, so any future bit-level model should condition on it. Second, the byte models run out of training data (not of structure) at order 4 to 5, which is where parameter sharing would start to pay.

The recommended next step is hierarchical byte-to-bit refinement before any neural bit predictor: use a cheap uncertainty signal to decide when to spend the extra eight bit-level steps, rather than always paying for them. The next article in the series tests that idea. A neural bit predictor would have to beat 2.5282 bits/byte while paying eight sequential steps per byte, which is a demanding target and should not be attempted before a byte-level neural or context-mixing baseline exists on the same split.

## Reproducing this

```text
git checkout 9e333dc
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,experiments]"
python scripts/fetch_corpus.py
python experiments/ngram_benchmark.py
```

Corpus checksum: `2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8`. Seed: `20250921`. Result file: `results/ngram_benchmark-20260921T183742Z.json`.

**NOTE:** the benchmark ran on base commit `53d2729` with the benchmark sources not yet committed. `experiments/ngram_benchmark.py` first appears in `9e333dc`, so that is the commit to check out. Whether a fresh run at `9e333dc` reproduces every figure was not checked for this article. The follow-up experiments reran the same code and split and reproduced the Step 1 baselines (byte N=3, N=4 and N=5) to four decimal places.

## Timeline

Both the experiment and the notebook entry date from 21 September 2026 (ISO 2026-09-21). This is part 2 of the TinyAI research log. The publication date is empty while the article is a draft.

**Previous:** [01-ai-as-substrate](01-ai-as-substrate.md) | **Next:** [03-gating-byte-to-bit](03-gating-byte-to-bit.md) | **All:** [timeline](../timeline.md)
