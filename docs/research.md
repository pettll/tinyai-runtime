# Research Notes

## Representation ladder

```text
semantic decision
      ↓
token
      ↓
character
      ↓
byte
      ↓
bit
```

The project does not assume that moving downward is better.

The lower the representation, the longer the sequence can become.

## Cross entropy

For predictions of symbols x:

```text
H = -1/N * sum(log2(P(correct symbol)))
```

For balanced random binary prediction:

```text
H = 1 bit/bit
```

Below that means the predictor has captured statistical structure.

## Compression connection

Good next-symbol prediction and compression are closely related: if a model knows what is likely to occur next, fewer bits are required to encode the sequence.

Future experiments should compare predictive cross entropy with actual compressed size.

## Important research distinction

A model can have excellent entropy while being too slow.

Therefore every experiment must report both information efficiency and computational efficiency.

## Future experiment

Compare:

```text
always-bit
always-byte
hierarchical byte->bit
```

where uncertainty determines whether a prediction is refined.

## Step 1: N-gram bit versus byte baseline

### Question

How much exploitable statistical structure does bit-level context give compared
with byte-level context, on held-out data, and at what cost in sequential
prediction steps, latency and memory?

### Setup

- **Dataset:** `data/enwik8`, 100,000,000 bytes, SHA-256
  `2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8`
  (see `docs/datasets.md` for licence and provenance).
- **Slice:** bytes 1,000,000 to 9,000,000 (8,000,000 bytes). The offset skips
  the XML header and the siteinfo block at the start of the dump, which are not
  representative of the body. The size is large enough to populate order-3 and
  order-4 byte contexts and small enough to run in a few seconds.
- **Split (contiguous, frozen):** train 1,000,000 to 7,400,000, validation
  7,400,000 to 8,200,000, test 8,200,000 to 9,000,000. Train, validation and
  test are disjoint byte ranges. Each slice is treated as standalone, so the
  first N symbols of a slice (which have no full context) are not evaluated and
  no held-out symbol borrows context from the training slice.
- **Models:** count-based N-gram (`tinyai.ngram.ConditionalCounts`) with
  additive (Lidstone) smoothing. Bits are MSB first, matching
  `BitRepresentation`. The `bit+pos` variant adds the position of the predicted
  bit within its byte (index mod 8) to the context, because a plain N-bit
  context with N below 8 cannot know where it sits inside a byte.
- **Smoothing:** alpha chosen per model from {0.001, 0.01, 0.05, 0.1, 0.5, 1.0}
  by lowest cross entropy on the **validation** split only. alpha = 1 is
  Laplace, alpha = 0.5 is the Krichevsky-Trofimov estimator; the grid is wider
  than that because large alphabets with sparse counts need a smaller alpha, as
  the selected values confirm. Unseen contexts fall back to the smoothed
  order-0 (unigram) distribution and are counted explicitly.
- **Seed:** 20250921 (used only for the sampling of contexts in the latency
  measurement; the models themselves are deterministic).
- **Hardware and runtime:** Apple M3, 8 cores, 16 GiB RAM, macOS 26.6 arm64,
  Python 3.14.3, numpy 2.5.3, tinyai 0.1.0, commit `6b58cf6`.
- **Raw results:** `results/ngram_benchmark-20260921T183742Z.json` (gitignored),
  produced by `experiments/ngram_benchmark.py`. Single run, single machine.

### Results (test split, 800,000 bytes = 6,400,000 bits)

Quality. Accuracy is top-1 per predicted symbol, so bit accuracy (out of 2
symbols) and byte accuracy (out of 256) are not comparable with each other;
cross entropy is.

| model | N | alpha | bits/bit | bits/byte | accuracy | unseen contexts | steps/byte |
|---|---|---|---|---|---|---|---|
| random | - | - | 1.0000 | 8.0000 | - | - | - |
| byte | 0 | 0.001 | 0.6414 | 5.1311 | 0.1401 | 0.000 % | 1 |
| byte | 1 | 0.05 | 0.4820 | 3.8562 | 0.2546 | 0.000 % | 1 |
| byte | 2 | 0.01 | 0.3913 | 3.1307 | 0.3759 | 0.048 % | 1 |
| byte | 3 | 0.01 | 0.3356 | 2.6849 | 0.4798 | 0.636 % | 1 |
| byte | 4 | 0.01 | **0.3160** | **2.5282** | 0.5464 | 3.145 % | 1 |
| byte | 5 | 0.01 | 0.3267 | 2.6139 | 0.5642 | 8.696 % | 1 |
| bit | 0 | 0.001 | 0.9957 | 7.9658 | 0.5386 | 0.000 % | 8 |
| bit | 1 | 0.001 | 0.9943 | 7.9545 | 0.5386 | 0.000 % | 8 |
| bit | 2 | 0.001 | 0.9782 | 7.8259 | 0.5554 | 0.000 % | 8 |
| bit | 4 | 1.0 | 0.9555 | 7.6441 | 0.5901 | 0.000 % | 8 |
| bit | 8 | 1.0 | 0.7261 | 5.8092 | 0.7460 | 0.000 % | 8 |
| bit | 16 | 0.5 | 0.4533 | 3.6264 | 0.8498 | 0.010 % | 8 |
| bit+pos | 0 | 1.0 | 0.7768 | 6.2140 | 0.6979 | 0.000 % | 8 |
| bit+pos | 1 | 1.0 | 0.7676 | 6.1411 | 0.7109 | 0.000 % | 8 |
| bit+pos | 2 | 1.0 | 0.7481 | 5.9848 | 0.7253 | 0.000 % | 8 |
| bit+pos | 4 | 0.001 | 0.6794 | 5.4350 | 0.7642 | 0.000 % | 8 |
| bit+pos | 8 | 0.1 | 0.5492 | 4.3934 | 0.8107 | 0.000 % | 8 |
| bit+pos | 16 | 0.5 | 0.4175 | 3.3397 | 0.8594 | 0.053 % | 8 |

Resources. Training is a single vectorised counting pass over 6,400,000 bytes
(51,200,000 bits). Warm latency is the mean of 1,000 single-context calls
through the pure-Python lookup path; cold latency is the first such call after
fitting. Batch throughput is the vectorised held-out evaluation, converted to
bytes per second so bit and byte models can be compared.

| model | N | model size | stored contexts | stored counts | train s | cold us/step | warm us/step | warm us/byte | batch MB/s |
|---|---|---|---|---|---|---|---|---|---|
| byte | 0 | 0.01 MB | 1 | 200 | 0.08 | 73.5 | 41.43 | 41.4 | 66.2 |
| byte | 1 | 0.18 MB | 200 | 10,510 | 0.08 | 40.8 | 28.25 | 28.3 | 44.0 |
| byte | 2 | 1.50 MB | 10,510 | 77,759 | 0.10 | 32.3 | 23.89 | 23.9 | 35.4 |
| byte | 3 | 6.56 MB | 77,759 | 293,070 | 0.13 | 36.7 | 21.41 | 21.4 | 30.2 |
| byte | 4 | 17.84 MB | 293,070 | 675,283 | 0.16 | 42.9 | 20.96 | 21.0 | 21.8 |
| byte | 5 | 35.30 MB | 675,283 | 1,193,023 | 0.21 | 33.3 | 18.57 | 18.6 | 18.7 |
| bit | 8 | 0.01 MB | 256 | 512 | 0.84 | 26.5 | 3.09 | 24.7 | 6.0 |
| bit | 16 | 2.57 MB | 50,957 | 84,240 | 0.97 | 18.0 | 3.51 | 28.1 | 3.8 |
| bit+pos | 8 | 0.10 MB | 1,813 | 3,429 | 0.79 | 16.9 | 3.14 | 25.1 | 5.2 |
| bit+pos | 16 | 4.35 MB | 94,163 | 130,399 | 1.08 | 23.3 | 3.66 | 29.3 | 3.2 |

Peak RSS for the whole process was 2.33 GB. That figure is dominated by the
driver's temporary int64 context arrays for the 51,200,000-bit training stream,
not by the models: the largest model state measured is 35.30 MB (byte order 5)
and 4.35 MB (bit+pos order 16). Peak RSS from `getrusage` is a monotonic
high-water mark, so the per-model increments in the JSON are lower bounds, not
per-model working sets. A streaming implementation would cut the process peak
substantially and is not a research finding.

### Compressor reference

On the same 800,000 byte test slice, **zlib level 9 reaches 2.9951 bits/byte**
and **lzma preset 9 reaches 2.4406 bits/byte**. This is a reference point, not a
like-for-like comparison: both compressors adapt to the test slice itself, code
whole blocks rather than one symbol at a time, and were not fitted on a disjoint
training slice. They are included only to show that the order-4 byte model
(2.5282 bits/byte) lands in the same region as general-purpose compression.

### Reading of the numbers

- Bit context alone is weak until it spans a whole byte. Orders 1, 2 and 4 buy
  0.006, 0.022 and 0.045 bits per bit against the random baseline of 1.0. The
  N = 0 bit-frequency baseline is 0.9957 bits/bit, which is the expected small
  gain from the bit stream being slightly unbalanced.
- Knowing where you are inside the byte is worth more than four bits of
  history. `bit+pos` at N = 0 (8 contexts, position only) reaches 6.2140
  bits/byte, better than a plain 4-bit context (7.6441) and close to a plain
  8-bit context (5.8092). The position feature helps at every order and the gap
  narrows as N grows, which is what one expects once the context is long enough
  to identify the position implicitly.
- Byte context wins per byte at every comparable memory budget. The best bit
  model, `bit+pos` at N = 16 (two bytes of history, 3.3397 bits/byte, 4.35 MB),
  is beaten by the byte model at N = 2 (3.1307 bits/byte, 1.50 MB) and clearly
  beaten by N = 3 and N = 4 (2.6849 and 2.5282 bits/byte).
- Byte models saturate at order 4 on this slice: order 5 is worse on test
  (2.6139) with 8.7 per cent unseen contexts, which is data sparsity, not a
  property of the representation. With more training data, order 5 would be
  expected to improve.
- The cost of the bit representation is eight sequential prediction steps per
  byte. Per single call the bit model is about seven times cheaper (3.1 us
  against 21.0 us for byte order 4), so the per-byte single-call latency is
  similar (about 25 us against 21 us), but in the vectorised batch path the byte
  models are roughly seven times faster per byte at better quality (21.8 MB/s
  for byte order 4 against 3.2 MB/s for `bit+pos` order 16).
- No evidence of leakage: train, validation and test are disjoint ranges,
  accuracy and cross entropy degrade smoothly with order, and the model that
  memorises most (byte order 5) is the one that gets worse on test.

### Caveats

- These are held-out numbers on one contiguous test slice of one corpus, from a
  single run on a single machine. Timings are not repeated and have no error
  bars.
- enwik8 is Wikipedia XML markup, not clean prose. Tag structure and the
  repeated markup vocabulary inflate the predictability of both representations
  and probably favour the byte models, which can key on whole markup symbols.
- The comparison is between two count-based N-gram models, not between the
  representations in general. A model class with parameter sharing (a neural
  predictor) can use a bit context very differently from a lookup table, so
  these numbers bound what **counting** extracts, not what is extractable.
- Additive smoothing with a single alpha and a one-step unigram fallback is the
  simplest defensible choice. Interpolated or backed-off estimators (Kneser-Ney,
  context mixing) would improve both sides, most of all the sparse high-order
  models. The ranking of bit against byte at equal history length is unlikely to
  invert, because both sides would gain.
- Accuracy is reported per predicted symbol and is therefore not comparable
  across representations; cross entropy in bits per byte is the comparable
  quantity.
- Model size is the state actually stored by the numpy backend (sorted key and
  count arrays), not a serialised file size, and it excludes Python object
  overhead.
- The bit models with small N cannot beat bytes trivially, and this is
  structural rather than an artefact: an N-bit context with N below 8 sees less
  information than one byte of history, and before adding the position feature
  it does not even know which bit of the byte it is predicting.

### Conclusion and recommendation

At the count-based baseline level, bit-level context exposes **less**
exploitable structure per unit of memory and per unit of time than byte-level
context, and it costs eight sequential prediction steps per byte instead of one.
Two bytes of bit history with the position feature (3.3397 bits/byte, 4.35 MB)
do not reach a plain order-2 byte model (3.1307 bits/byte, 1.50 MB), which is
smaller, trains in a tenth of the time and evaluates about eleven times faster
per byte; the order-3 and order-4 byte models are further ahead still. The
decision gate therefore answers: a flat bit-level predictor is not the promising
direction on this evidence.

Two findings do carry forward. First, the position-within-byte feature is cheap
and clearly useful, so any future bit-level model must condition on it;
comparisons that omit it understate bit models badly. Second, the byte models
run out of training data (not of structure) at order 4 to 5, which is where
parameter sharing would start to pay.

Recommended next step: **hierarchical byte-to-bit refinement before a neural bit
predictor.** The order-4 byte model already beats zlib level 9 (2.5282 against
2.9951 bits/byte) and sits within about 0.09 bits/byte of lzma preset 9, and its
errors are concentrated (top-1 accuracy 0.5464 at order 4), so the
useful question is whether a cheap uncertainty signal can decide when to spend
the eight extra bit-level steps, rather than always paying them. A neural bit
predictor would have to beat 2.5282 bits/byte while paying eight sequential
steps per byte; that is a demanding target and it should not be attempted before
a byte-level neural or context-mixing baseline exists to compare against on the
same split.

## Step 2: adaptive predictive resolution (byte to bit refinement)

### Question

Can a predictor run a cheap byte-level prediction first and invoke a bit-level
prediction only when the byte-level uncertainty warrants the extra sequential
work? Decision gate: does adaptive resolution move the bits-per-byte versus
sequential-work frontier?

### Setup

- **Dataset, slice and split:** identical to Step 1. `data/enwik8`, SHA-256
  `2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8`, bytes
  1,000,000 to 9,000,000, contiguous train 1,000,000 to 7,400,000, validation
  7,400,000 to 8,200,000, test 8,200,000 to 9,000,000.
- **Cheap model:** byte order-4 count model, alpha 0.01, unigram fallback.
  17.84 MB of state, 293,070 stored contexts, **1** sequential step per byte.
- **Expensive model:** bit count model with a 16-bit context plus the position
  of the bit inside its byte, alpha 0.5, unigram fallback. 4.35 MB of state,
  94,163 stored contexts, **8** sequential steps per byte.
- **Alignment:** every evaluated byte must have both a full 4-byte and a full
  16-bit context, so evaluation starts at byte 4 of each split: 799,996 bytes
  on validation and 799,996 on test.
- **Chosen on validation only:** smoothing alpha (grid 0.001 to 1.0), the
  mixing weight w (grid 0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0), every gate
  threshold (quantiles of the validation gate signal), the benefit-gate bins
  and their estimated gains. All reported figures are on **test**.
- **Seed:** 20250921 (used only to sample positions for the single-call latency
  measurement; the models and the evaluation are deterministic).
- **Hardware and runtime:** Apple M3, 8 cores, 16 GiB RAM, macOS 26.6 arm64,
  Python 3.14.3, numpy 2.5.3, tinyai 0.1.0, commit `be4b5e0` (plus the
  uncommitted step 2 sources listed below).
- **Raw results:** `results/hierarchical_benchmark-20260921T185858Z.json`
  (gitignored), produced by `experiments/hierarchical_benchmark.py`. Single run,
  single machine.

**Step 1 reproduced exactly** in this driver before anything else was measured:
byte N=4 gives 2.5282 bits/byte and bit+pos N=16 gives 3.3397 bits/byte on the
Step 1 evaluation sets, matching the Step 1 table to four decimal places.

### The refined distribution, and why it is a valid distribution

A byte distribution `P(byte | ctx)` already induces exact bit conditionals. With
bits written most significant first, the bytes sharing a prefix form a
contiguous block, so

```text
P(bit_i = b | b_0 .. b_(i-1), ctx) = mass(prefix + b) / mass(prefix)
```

and multiplying the eight conditionals back together returns exactly
`P(byte | ctx)`. Re-expressing the byte model at bit resolution therefore adds
nothing at all, which is why the cascade must combine two **different** models.
Here the bit model conditions on 16 previous bits and on the position inside the
byte, neither of which the order-4 byte model sees in that form.

The refined predictor interpolates the two conditionals per bit:

```text
Q(bit_i = 1 | prefix, ctx) = (1 - w) * P_byte(bit_i = 1 | prefix, ctx)
                             + w * P_bit(bit_i = 1 | 16 previous bits, i)

Q(byte | ctx) = product over i of Q(bit_i | prefix, ctx)
```

Each factor is a convex combination of two Bernoulli probabilities, so it lies
in [0, 1] and its two outcomes sum to 1. A product of eight such factors over
the complete binary tree of depth 8 puts non-negative mass on each of the 256
leaves summing to 1, so `Q` is a proper byte distribution for every w in [0, 1].
`w = 0` recovers the byte model exactly and `w = 1` is replacement by the bit
model. `tinyai.hierarchy.refined_byte_distribution` builds the whole 256-value
vector and `tests/test_hierarchy.py` checks normalisation by enumeration, both
endpoints, and that the vectorised path (which only walks the true byte's
branch, all that cross entropy needs) agrees with it.

**The gate never sees the target.** Every gate signal is a function of the byte
model's distribution alone, computed before the true byte is revealed. The one
exception is the oracle, which is labelled as such and is not deployable.

Two operating-point rules are used for the gates, both fitted on validation.
'Best on validation' is the threshold with the lowest validation bits per byte.
The driver's printed 'budget rule' row is the smallest refine rate that keeps 90
per cent of the validation gain (this is the 22.3 per cent entropy row, which
retains 85 per cent of the gain on test). Both are reported; neither looks at
the test split.

Validation selected **w = 0.1** for the bit cascade (validation bits/byte:
2.4506 at w = 0, 2.3953 at 0.05, **2.3861 at 0.1**, 2.4030 at 0.2, 2.5851 at
0.5, 3.2986 at 1.0).

### Frontier (test split, 799,996 bytes)

`steps/B` is the mean sequential prediction steps per byte: 1 for a byte-only
byte and 1 + 8 for a refined one. `CPU s/MB` composes measured components of
the vectorised chunked path (byte path 0.446 s/MB, gate signals 0.846 s/MB,
refinement 1.618 s/MB) as `byte + gate (gated variants only) + refined fraction
x refine`; it counts deriving the bit conditionals from the byte distribution
and computing the gate signal, and it is CPU time, not wall-clock.

| variant | bits/byte | bits/bit | refined | steps/B | CPU s/MB | model size |
|---|---|---|---|---|---|---|
| 1. byte N=4 alone | **2.5282** | 0.3160 | 0.000 | 1.000 | 0.45 | 17.84 MB |
| 2. bit+pos N=16 alone | **3.3397** | 0.4175 | 1.000 | 8.000 | not isolated | 4.35 MB |
| 3. always refine (w = 0.1) | **2.4521** | 0.3065 | 1.000 | 9.000 | 2.06 | 22.19 MB |
| 4. entropy gate, q = 0.07 | 2.4901 | 0.3113 | 0.077 | 1.617 | 1.42 | 22.19 MB |
| 4. entropy gate, q = 0.14 | 2.4751 | 0.3094 | 0.150 | 2.201 | 1.53 | 22.19 MB |
| 4. entropy gate, q = 0.21 | 2.4638 | 0.3080 | 0.223 | 2.787 | 1.65 | 22.19 MB |
| 4. entropy gate, q = 0.29 | 2.4514 | 0.3064 | 0.295 | 3.359 | 1.77 | 22.19 MB |
| 4. entropy gate, q = 0.57 (best on validation) | **2.4334** | 0.3042 | 0.575 | 5.597 | 2.22 | 22.19 MB |
| 5. confidence gate, q = 0.21 | 2.4817 | 0.3102 | 0.220 | 2.756 | 1.65 | 22.19 MB |
| 5. confidence gate, q = 0.29 | 2.4665 | 0.3083 | 0.292 | 3.333 | 1.76 | 22.19 MB |
| 5. confidence gate, q = 0.57 | 2.4407 | 0.3051 | 0.576 | 5.604 | 2.22 | 22.19 MB |
| 5. confidence gate, q = 0.71 (best on validation) | 2.4369 | 0.3046 | 0.716 | 6.729 | 2.45 | 22.19 MB |
| 6. benefit gate, price 0.05 bits/step | 2.4882 | 0.3110 | 0.090 | 1.722 | 1.44 | 22.19 MB |
| 6. benefit gate, price 0.02 bits/step | 2.4628 | 0.3079 | 0.219 | 2.748 | 1.65 | 22.19 MB |
| 6. benefit gate, price 0.01 bits/step | 2.4456 | 0.3057 | 0.342 | 3.736 | 1.84 | 22.19 MB |
| 6. benefit gate, price 0.005 bits/step | 2.4376 | 0.3047 | 0.464 | 4.710 | 2.04 | 22.19 MB |
| 6. benefit gate, price 0.0005 bits/step | 2.4335 | 0.3042 | 0.588 | 5.702 | 2.24 | 22.19 MB |
| 7. oracle gate (not deployable) | **2.3671** | 0.2959 | 0.302 | 3.412 | 0.93 | 22.19 MB |
| 7b. oracle + cost of signalling the flag | **3.2502** | 0.4063 | 0.302 | 3.412 | 0.93 | 22.19 MB |
| 8. ablation: byte N=4 mixed with byte N=3 (w = 0.3) | **2.4138** | 0.3017 | n/a | 1.000 | 2.26 or more | 24.40 MB |

Full 15-point sweeps for both gates and the seven benefit-gate prices are in the
raw JSON; the rows above are a readable subset of the same curves.

Peak RSS for the whole driver process was **0.937 GB** against Step 1's 2.33 GB,
a 60 per cent reduction, obtained by counting the bit model in 500,000-byte
chunks with int32 context ids into a dense bincount accumulator and by chunking
the held-out pass at 16,384 bytes. Nothing proportional to the 51,200,000-bit
training stream is materialised in int64 any more. `ru_maxrss` is a monotonic
high-water mark for the process, so this is the peak of the whole run; the
step-by-step readings in the JSON show it rising from 0.40 GB after both models
are fitted to 0.94 GB during the held-out passes, where the remaining cost is
the driver's own per-byte arrays (nine mixing weights x two splits x two model
families), not the models. Model state is 22.19 MB for the cascade.

Single-call path (pure-Python lookup, 300 warm calls, seed 20250921): byte-only
37.8 us per byte warm (87.6 us cold), refined 72.5 us per byte warm (97.8 us
cold). The refined path is about 1.9x the byte-only path per byte, not 9x,
because the eight bit lookups are individually much cheaper than one 256-value
byte lookup. In the vectorised path the ratio is worse (2.06 against 0.45
s/MB), because there the byte distribution is nearly free per byte.

### The questions, answered with numbers

**(a) Does always-refine beat byte N=4 alone?** Yes, but barely: 2.4521 against
2.5282 bits/byte, a gain of **0.0761 bits/byte (3.0 per cent relative)**, paid
for with 9 sequential steps per byte instead of 1 and 2.06 against 0.45 CPU
seconds per MB (4.6x).

**(b) Does a gated point reach most of that gain at clearly less sequential
work?** Yes, and it does better than that. The entropy gate reaches:

- 50 per cent of the always-refine gain (2.4901 bits/byte) refining **7.7 per
  cent** of bytes, at 1.62 steps/byte
- 85 per cent of the gain (2.4638) refining **22.3 per cent** of bytes, at 2.79
  steps/byte
- **100 per cent** of the gain (2.4514, marginally better than always-refine)
  refining **29.5 per cent** of bytes, at 3.36 steps/byte

Beyond that the gated cascade **overtakes** always-refine: the best point chosen
on validation, refining 57.5 per cent of bytes at 5.60 steps/byte, reaches
2.4334 bits/byte, 0.0187 better than refining everything. Refining a confident
byte actively hurts, so the gate is not only a cost saving, it is also an
accuracy gain. The gating mechanism itself works.

**(c) How far are the practical gates from the oracle?** The oracle reaches
2.3671 (gain 0.1611 over byte-only) refining 30.2 per cent of bytes. The best
practical gate reaches 2.4334 (gain 0.0948), so practical gates capture
**58.8 per cent of the oracle's gain**. The oracle is not a real upper bound on
anything deployable: telling a decoder which branch was taken costs the
empirical entropy of the refine flag, **0.8831 bits/byte** at a 30.2 per cent
refine rate, which takes the honest oracle figure to **3.2502 bits/byte**, worse
than the byte model alone by 0.72. The oracle is a diagnostic, not a target.

**(d) Entropy or top probability?** Entropy, consistently, at every matched
amount of work: 2.4638 against 2.4817 at about 22 per cent refined, 2.4514
against 2.4665 at about 29 per cent, 2.4358 against 2.4453 at about 50 per cent,
and 2.4334 against 2.4369 at each gate's own validation-chosen best point. The
margin is small (0.004 to 0.018 bits/byte) but it never inverts. The benefit
gate, which bins the entropy signal and prices the extra steps on validation, is
about level with the raw entropy gate (2.4628 at 21.9 per cent refined against
2.4638 at 22.3 per cent) and gives a more interpretable knob: a price in bits
per extra sequential step.

**(e) Is the gain from the bit model's different information, or just from
mixing two models?** **Mostly from mixing.** The ablation replaces the bit model
with a second byte model (order 3) under exactly the same per-bit interpolation
rule, with w chosen on validation the same way (w = 0.3). It reaches **2.4138
bits/byte at 1 sequential step per byte** - better than always refining with the
bit model (2.4521 at 9 steps) and better than the best gated bit cascade (2.4334
at 5.60 steps). The entire byte-to-bit cascade is therefore dominated by a
cheaper mixture that never leaves the byte representation.

What this does and does not establish. It does establish that on this corpus,
with these models, the bit level is not where the extra information is: the gain
tracks the standalone quality of the second model (byte N=3 alone is 2.6849
bits/byte from Step 1, bit+pos N=16 alone is 3.3397) rather than its
representation. It does not establish that bit-level information is worthless in
general: only one bit model was tested, only linear interpolation was tested,
and the ablation mixture was not itself gated, so its own frontier is unmeasured.

### Caveats

- enwik8 is Wikipedia XML markup, not clean prose. Repeated tag vocabulary
  inflates the predictability of both representations and favours byte models,
  which can key on whole markup symbols.
- One contiguous test slice of one corpus, a single run on a single machine, no
  repeats and no error bars on any timing.
- Count-based models only. A model class with parameter sharing could use a bit
  context very differently from a lookup table; these numbers bound what
  **counting** extracts.
- Linear interpolation in probability space is the simplest defensible mixing
  rule and the only one tested. Logarithmic (geometric) mixing, per-context
  weights, or a weight that depends on the gate signal were not tried and could
  change the picture, most likely in favour of both cascades.
- A single global mixing weight is used for every byte. The cascade is not
  allowed to adapt w to the context, which the oracle gap suggests would help.
- Sequential steps per byte is a model of latency on a machine that cannot
  parallelise dependent predictions. It is not wall-clock time. The measured CPU
  times are given alongside it precisely because the two disagree: the refined
  path is 9x the steps but 1.9x the single-call latency and 4.6x the vectorised
  CPU time.
- The gate cost (0.846 CPU s/MB) covers both signals computed together, because
  they were timed together; a deployment needs only one and would pay less, but
  that was not measured separately. It is still larger than the byte prediction
  itself (0.446 s/MB), which is a real and slightly uncomfortable finding: a
  256-value entropy is not free.
- The ablation's CPU time is a lower bound (2.26 s/MB or more): the derivation
  of the byte model's own bit conditionals is shared with the refinement path and
  was timed in that bucket, not isolated.
- The oracle reads the target and is reported twice, once naively and once with
  the cost of signalling its choice. Only the second figure is comparable with
  the deployable variants.

### Conclusion and recommendation

The decision gate asked whether adaptive resolution moves the bits-per-byte
versus sequential-work frontier. The result is **split, and on balance
negative for the byte-to-bit ladder**.

The gating mechanism works. Uncertainty from the cheap model is a genuinely
useful signal: at 29.5 per cent of bytes refined (3.36 steps/byte instead of 9)
the entropy gate already matches always-refine, and past that it beats it,
because refining a confident byte makes the prediction worse. Entropy is a
better gate signal than the top probability at every matched refine rate, and
pricing the extra steps on validation (the benefit gate) gives the same frontier
with an interpretable knob.

The byte-to-bit ladder does not. Always refining buys only 0.0761 bits/byte over
byte N=4 (3.0 per cent), and mixing the same byte model with a **cheaper byte
N=3 model** under the identical rule buys 0.1144 bits/byte at one sequential
step per byte. The expensive level is beaten by a cheap one from the same
representation. On this evidence bit-level refinement is not worth its eight
sequential steps on enwik8 with count-based models, and the Step 1 conclusion
stands rather than being overturned.

Recommended next step: **keep the gate, change what it escalates to.** The
experiment to run is a gated mixture over byte models of different orders (for
example order 4 gated up to order 5 or 6, or a gated context-mixing backoff),
measuring whether the gate pays for the larger table lookups and the memory they
cost, on the same split and with the same frontier reporting. The machinery in
`tinyai.hierarchy` is representation-agnostic and already supports it: the only
change is which distribution the expensive branch produces. Revisit bit-level
refinement only if a bit model appears that is competitive standalone; until
then the cascade inherits the weaker model's weakness. Before either, consider
whether the mixing rule itself (linear, single global weight) is the binding
constraint, since it is the least justified choice in this design.

## Step 2b: adaptive predictive model resolution

### Question

Step 2 falsified the stronger form of the hypothesis. The gate worked, but the
escalation target was wrong: mixing byte N=4 with byte N=3 (2.4138 bits/byte)
beat every bit cascade. Step 2b keeps the representation fixed at bytes and
varies the **model** instead. Can a runtime choose predictive complexity
dynamically within one representation, and does that move the quality versus
compute frontier?

### Novelty, stated plainly

Nothing in this section is a new prediction algorithm. Adaptive model selection,
variable-order back-off and the mixing of several context orders are established
techniques; PPM, context mixing and variable-order Markov models all do versions
of this, and the results below should be read as a rediscovery of known
behaviour on a specific corpus, not as a contribution to modelling. TinyAI
claims no novelty for the predictors or the mixing rule.

The research question is a different one: whether such established techniques
can serve as **implementations of a broader runtime abstraction** - a predictor
interface that can select prediction resolution, model complexity and
computational cost at runtime according to uncertainty and resource constraints.
Any novelty this project can claim has to be demonstrated by the abstraction,
the runtime, the interfaces, the composition model or empirical properties of
those, not by rediscovering context mixing. This project prefers rediscovering a
known technique experimentally, with its costs measured, to presenting it as
new. The variants below are therefore named after the known technique wherever
one exists, and are treated as baselines and building blocks.

### Setup

The frozen Step 1 split, unchanged: `data/enwik8` bytes 1,000,000 to 9,000,000,
split contiguously into 80 per cent train (1,000,000-7,400,000), 10 per cent
validation (7,400,000-8,200,000) and 10 per cent test (8,200,000-9,000,000).
Corpus SHA-256 `2b49720ec4d78c3c9fabaee6...` (full value in the results file).
Seed 20250921. Provenance: the first run (`results/model_resolution_benchmark-20260921T191626Z.json`) recorded base commit `e1198af`; the Step 2b sources were uncommitted at the time and were committed immediately afterwards (see `docs/timeline.md`). Two further runs (base commits `5cc80d3` and later) reproduced every non-timing number identically. Count-based byte models only, orders N = 2 to 6, additive
smoothing, unseen contexts backing off to the smoothed unigram.

Discipline. Every smoothing alpha, every gate signal, every threshold, every
threshold direction and every weight vector is fitted or selected on the
**validation** split. The selection is then locked and the test split is scored
once. Nothing in this section was chosen on test. All five orders were selected
alpha = 0.01.

Alignment. Every evaluated byte has a full six-byte context, so all orders are
scored on exactly the same 799,994 test bytes and 799,994 validation bytes. The
Step 1 reproduction is run on Step 1's own (unaligned) evaluation set.

**Step 1 reproduction, exact**: N=3 2.6849, N=4 2.5282, N=5 2.6139 bits/byte,
matching Step 1 to four decimal places. N=2 is 3.1307 and N=6 is 2.8582.
Unseen-context fractions on test: 0.05 per cent (N=2), 0.64 (N=3), 3.15 (N=4),
8.70 (N=5), 16.04 (N=6) per cent.

Two selection rules are kept distinct and named throughout:

- **validation minimum**: the threshold and direction minimising validation
  bits/byte.
- **budget rule**: the smallest validation escalation rate that keeps 90 per
  cent of the gain always-escalate buys over N=4. On this data the budget rule
  produced **no rows at all**, because always-escalate is *worse* than N=4 on
  validation, so the gain it is a fraction of is negative and the rule is
  undefined. That is reported rather than quietly replaced.

### Variants

| Group | Variant | Known technique it is |
| --- | --- | --- |
| 1 | byte N=2..6 alone | order-N Markov baselines |
| 2 | N=5 / N=6 always, backing off to N=4 on an unseen context | variable-order back-off |
| 3 | N=4 escalating to N=5 or N=6 under a gate signal | gated variable-order selection |
| 4 | N4/N5, N4/N6, N4/N5/N6 linear pool, one global weight vector | static context mixing |
| 5 | N4/N5/N6 linear pool, weights from a cheap context signal | adaptive context mixing |
| 6 | N2..N6 linear pool, one global weight vector | ordinary context mixing / PPM-like reference |

Combination rules. **Selection** (a gate) picks exactly one component per byte;
**mixing** (a linear pool `Q(s) = sum_k w_k P_k(s)`) averages them. A linear pool
of proper distributions is proper, because summing over the alphabet gives
`sum_k w_k = 1`; `tests/test_model_resolution.py` checks normalisation against a
pure-Python reference. Global weights are fitted by EM on validation with
uniform initialisation (deterministic, and each iteration cannot decrease the
validation likelihood). Context-dependent weights are the same EM run once per
bin, with a global-weight fallback for any bin holding fewer than 5,000
validation bytes.

The free seen-check on the higher-order context is part of **every** gate. An
unseen N=5 or N=6 context has nothing to say, so escalating into it would only
swap a real estimate for the back-off; keeping the check is exactly
variable-order back-off, and any further signal restricts escalation beyond it.

### Cost axes

Every byte model is one sequential step, so Step 1 and Step 2's steps-per-byte
axis cannot separate these variants. The discriminating axes are model lookups
per byte, measured CPU seconds per MB (vectorised chunked path, `process_time`,
divided by evaluated megabytes), peak RSS and model size.

Measured cost of each gate signal, CPU s/MB, against a byte N=4 prediction at
**0.069 s/MB**:

| Gate signal | Needs the dense 256-vector | CPU s/MB | Multiple of one prediction |
| --- | --- | --- | --- |
| seen-check on the higher-order context | no | 0.071 | 1.0x |
| total count of the N=4 context | no | 0.077 | 1.1x |
| distinct successors of the N=4 context | no | 0.077 | 1.1x |
| entropy over the observed successors only | no | 0.077 | 1.1x |
| top probability | yes | 0.491 | 7.1x |
| full 256-value entropy | yes | 1.293 | 18.7x |

The Step 2 finding is confirmed and sharpened. The dense distribution alone
costs 0.446 s/MB, 6.4x the prediction that produces the number the caller wants;
the entropy on top of it costs a further 0.847 s/MB. The three cheap signals
share one figure because the implementation returns them together, so 0.077 s/MB
is an upper bound for any one of them.

### Frontier and cost table (test split, 799,994 bytes)

| Variant | bits/byte | validation | gap | escalated | lookups/byte | CPU s/MB | gain over N=4 | gain per extra CPU s/MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| byte N=2 alone | 3.1307 | 3.0842 | +0.0465 | - | 1.00 | 0.038 | -0.6025 | - |
| byte N=3 alone | 2.6849 | 2.6350 | +0.0498 | - | 1.00 | 0.052 | -0.1567 | - |
| **byte N=4 alone** | **2.5282** | 2.4506 | +0.0775 | - | 1.00 | 0.069 | 0 | - |
| byte N=5 alone | 2.6139 | 2.5271 | +0.0868 | - | 1.00 | 0.084 | -0.0857 | negative |
| byte N=6 alone | 2.8582 | 2.7750 | +0.0833 | - | 1.00 | 0.093 | -0.3300 | negative |
| N=5 always, back-off to N=4 | 2.5809 | 2.4935 | +0.0873 | 0.913 | 2.00 | 0.225 | -0.0527 | negative |
| N=6 always, back-off to N=4 | 2.6899 | 2.6097 | +0.0802 | 0.840 | 2.00 | 0.234 | -0.1617 | negative |
| gate N4->N5, seen only | 2.5809 | 2.4935 | +0.0873 | 0.913 | 1.91 | 0.217 | -0.0527 | negative |
| **gate N4->N5, N=4 context count** | **2.4992** | 2.4179 | +0.0813 | 0.537 | 1.54 | 0.191 | +0.0290 | 0.238 |
| gate N4->N5, distinct successors | 2.5265 | 2.4448 | +0.0817 | 0.320 | 1.32 | 0.173 | +0.0017 | 0.017 |
| gate N4->N5, sparse entropy | 2.5282 | 2.4506 | +0.0775 | 0.000 | 1.00 | 0.146 | 0 | - |
| gate N4->N5, full entropy | 2.5181 | 2.4375 | +0.0806 | 0.437 | 1.44 | 1.398 | +0.0101 | 0.008 |
| gate N4->N5, top probability | 2.5296 | 2.4481 | +0.0815 | 0.525 | 1.52 | 0.604 | -0.0014 | negative |
| gate N4->N6, seen only | 2.6899 | 2.6097 | +0.0802 | 0.840 | 1.84 | 0.219 | -0.1617 | negative |
| gate N4->N6, any other signal | 2.5282 | 2.4506 | +0.0775 | 0.000 | 1.00 | 0.146-1.362 | 0 | - |
| mixture N4/N5, global weights | 2.3879 | 2.3139 | +0.0741 | - | 2.00 | 0.160 | +0.1402 | 1.542 |
| mixture N4/N6, global weights | 2.3746 | 2.3026 | +0.0721 | - | 2.00 | 0.169 | +0.1535 | 1.533 |
| mixture N4/N5/N6, global weights | 2.3583 | 2.2854 | +0.0729 | - | 3.00 | 0.253 | +0.1699 | 0.924 |
| **mixture N4/N5/N6, weights by seen-pattern x count bin** | **2.3411** | 2.2679 | +0.0732 | - | 3.00 | 0.416 | +0.1871 | 0.540 |
| mixture N4/N5/N6, weights by sparse-entropy bin | 2.3490 | 2.2754 | +0.0736 | - | 3.00 | 0.344 | +0.1792 | 0.651 |
| **mixture N2..N6, global weights (context mixing)** | **2.2746** | 2.2102 | +0.0644 | - | 5.00 | 0.345 | +0.2536 | 0.920 |

Fitted global weights (validation, EM): N4/N5 = (0.466, 0.534); N4/N6 =
(0.614, 0.386); N4/N5/N6 = (0.466, 0.307, 0.227); N2..N6 =
(0.048, 0.159, 0.307, 0.328, 0.159).

Model size and memory: 1.5, 6.6, 17.8, 35.3 and 57.5 MB of count state for
N = 2 to 6, holding 10,510 / 77,759 / 293,070 / 675,283 / 1,193,023 stored
contexts. The cached per-context sparse-entropy table adds 0.08 to 9.54 MB for
the order that uses it. **Peak RSS for the whole run, all five models resident:
0.633 GB**, down from 0.937 GB in Step 2 and 2.33 GB in Step 1, with the same
chunked, fixed-width approach.

### The questions, answered with numbers

**(a) Does the gate pay against always-expensive once its own signal is
counted?** Against always-expensive, yes; against doing nothing, barely. N=5
always with back-off is 2.5809 bits/byte, which is *worse* than N=4 alone
(2.5282) at 3.3x the CPU. The best gate, escalating on the N=4 context count,
reaches 2.4992 at 53.7 per cent escalation and 0.191 s/MB, so gating beats
always-escalating by 0.0817 bits/byte and is the only escalation variant that
beats the base model at all. But the win over the base model is +0.0290
bits/byte for 2.8x the CPU. The Step 2 conclusion that the gate mechanism works
survives; the conclusion that escalation is worth paying for does not.

**(b) Which gate signal is best per unit of CPU?** The total count of the N=4
context, by a wide margin: +0.0290 bits/byte for 0.122 extra CPU s/MB, i.e.
0.238 bits/byte per extra s/MB. The full 256-value entropy - the signal Step 2
used - is 31x worse per unit of CPU (0.008), because it costs 1.293 s/MB and
buys only +0.0101. The top probability is worse than useless here: it costs
0.491 s/MB and its validation-minimum point loses 0.0014 bits/byte on test. The
free seen-check alone is not a usable gate; it escalates 91.3 per cent of bytes
and reproduces always-expensive. Every signal except the count leaves the
N4->N6 gate at zero escalation: on validation, no threshold on them made
escalating to N=6 worth it.

**(c) Do context-dependent weights beat one global weight, and beat gating?**
Both, clearly. Context-dependent weights on the same three components give
2.3411 against 2.3583 for one global vector, a gain of 0.0172 bits/byte, and
they beat the best gate (2.4992) by 0.1581 bits/byte. The fitted table is
interpretable and behaves as the hypothesis predicts: in the bin where neither
the N=5 nor the N=6 context was seen and the N=4 count is low, N=4 carries
weight 0.602; in the bin where both higher contexts were seen and the N=4 count
is in the top quartile, the weights shift to (0.205, 0.350, 0.445) and N=6
carries the most. Twelve of the sixteen bins were populated; four were empty and
kept the global vector. The cheaper sparse-entropy binning (8 bins, all
populated) gives 2.3490 at lower CPU (0.344 against 0.416 s/MB), so if the
context-dependent table has to be paid for, entropy bins are the better buy.

**(d) How far is plain static N=2..6 mixing, and is any of this beyond ordinary
context mixing?** Plain mixing wins outright: 2.2746 bits/byte at five lookups
and 0.345 s/MB, better than every adaptive variant here, including the
context-dependent one, and at less CPU than the context-dependent N4/N5/N6
table. Nothing measured in this section is beyond ordinary context mixing. The
adaptive variants are *worse* than simply mixing more orders with fixed weights.
Honest reading: within one representation and with count-based models, the
adaptive machinery is a more expensive way of reaching a point that plain
context mixing already passes.

**(e) Validation versus test generalisation gap.** Every variant loses between
+0.0465 and +0.0873 bits/byte going from validation to test, and the gap is
essentially flat across variants regardless of how many parameters were selected
on validation. The context-dependent mixture (48 fitted weights across 16 bins)
has a gap of +0.0732, statistically indistinguishable from the single global
three-weight vector's +0.0729 and smaller than the *zero-parameter* N=4 baseline
gap of +0.0775. So the gap is a property of the split - the test slice is
simply harder than the validation slice - not evidence of overfitting. The
guard rails (few bins, a 5,000-byte minimum population, a global fallback) did
their job, and the ranking of variants on validation is preserved on test.

**(f) What this implies for "predict which predictor to trust".** The idea is
sound and measurable: the weight table learned on validation transfers to test
and is interpretable, and the signals it needs are free or nearly free. But at
this scale the decision it makes is worth less than simply consulting more
models. Deciding *which* predictor to trust paid +0.0172 bits/byte; deciding to
trust *all of them* paid +0.0864 more than that. Adaptivity pays when a lookup
is expensive relative to the decision, and a count-table lookup is not.

### What this implies for the predictor interface

This is input to the Step 4 interface extraction; no protocol is implemented
now. Listing only what the code and results actually needed:

- **A distribution over the alphabet**, or at least the probability it assigns
  to a given symbol. The mixing path only ever needed `P(observed symbol)`, not
  the dense 256-vector, and that is what made five-component mixing affordable
  (0.007 s/MB to mix). An interface that forces a dense vector out of every
  predictor would have made the cheap variants 6.4x more expensive.
- **A cheap uncertainty or support signal, separate from the prediction call.**
  The useful signals here were the support of the context (its observation
  count, its number of distinct successors) rather than the entropy of the
  output. A `Prediction.uncertainty` field computed from the distribution would
  have been the *worst* of the measured options. The interface should let a
  predictor advertise a signal it can produce cheaply, and let the runtime pay
  for a dense one only on request.
- **A "do I cover this context" query that is free.** The seen-check is what
  makes back-off expressible at all. It is a capability question, not a
  prediction.
- **A cost estimate per call**, in the currency the runtime is budgeting. Steps
  per byte was sufficient in Step 2 and is useless here; lookups and measured
  CPU per MB were both needed, and they ranked variants differently.
- **Composition as a first-class operation**, with both selection (pick one) and
  mixing (pool several) available, plus somewhere to hang a small fitted weight
  table keyed on a context signal. The empirical result is that the runtime
  should default to mixing and treat selection as the special case, which is the
  opposite of how Step 2 framed it.

### Caveats

- enwik8 is Wikipedia XML markup, not clean prose. Repeated tag vocabulary
  inflates predictability and favours high-order byte models that key on whole
  markup tokens. A clean-prose corpus was flagged as untested in Step 2 and is
  still untested.
- One contiguous test slice of one corpus, one run on one machine (Apple M3,
  8 cores, 16 GB, macOS 26.6, Python 3.14.3, numpy 2.5.3), no repeats and no
  error bars on any timing. CPU seconds per MB should be read as a ratio between
  variants measured together, not as a portable absolute.
- Count-based models only. These numbers bound what **counting** extracts. A
  model class with parameter sharing would have a different cost profile and
  could change which side of the frontier adaptivity falls on.
- The cost of the free seen-check is over-stated. The implementation computes
  the count, the distinct-successor count and the sparse entropy in the same
  call, so 0.071 s/MB is an upper bound and the truly free version was not
  measured separately. The same applies to the three cheap signals sharing
  0.077 s/MB.
- The sparse-entropy signal is a cached per-context table built once, so its
  cost is memory (up to 9.54 MB) rather than CPU. A deployment that cannot hold
  the table would pay more per call than measured here.
- The budget rule produced no operating points, because always-escalate is worse
  than the base model, so only the validation-minimum rule is reported for the
  gates. The two rules were kept distinct as required, but only one was usable.
- Linear pooling with EM-fitted weights is the only mixing rule tested.
  Logarithmic (geometric) mixing, which is what strong context-mixing
  compressors actually use, was not tried and would very likely do better. The
  gap between the N2..N6 reference here (2.2746) and what a real context-mixing
  compressor achieves on enwik8 is therefore not a measure of anything.
- Escalation and every gate signal read only context ids and the base model's
  own output; none reads the target. The oracle gate from Step 2 was not
  repeated here.
- Model sizes are in-memory count-table sizes, not serialised sizes.

### Conclusion and recommendation

The decision gate asked whether adaptive predictive model complexity moves the
quality versus compute frontier. On this evidence the answer is **no, and this
is a negative result worth recording**.

Three findings, in order of confidence.

1. **Gating beats always-expensive, and both lose to the base model or to
   mixing.** Escalating to a higher order is a bad trade on this corpus because
   the higher-order models are individually *worse* (N=5 alone 2.6139, N=6 alone
   2.8582, against N=4's 2.5282). The gate correctly recovers most of what
   always-escalating throws away, and the single best gate does beat N=4 by
   0.0290 bits/byte, but it pays 2.8x the CPU to do it.
2. **Cheap gate signals dominate expensive ones.** The whole entropy-gate
   apparatus from Step 2 is not worth its cost inside one representation. The
   count of the base context is 31x better per unit of CPU than the full
   256-value entropy, and the full entropy costs 18.7x a prediction. If a gate
   is kept anywhere in this project, it should read the model's support, not the
   entropy of its output.
3. **Mixing dominates selection, and plain mixing dominates adaptive mixing.**
   The best adaptive variant is 2.3411 bits/byte at 0.416 s/MB; static N2..N6
   mixing is 2.2746 at 0.345 s/MB - better on both axes simultaneously. The
   frontier is not moved by adaptivity; it is moved by consulting more models
   and averaging them, which is ordinary context mixing and has been known for
   decades.

The "predict which predictor to trust" idea is not refuted, but it is
outperformed by "trust all of them in fixed proportion" in the regime tested.
Context-dependent weights did beat global weights by 0.0172 bits/byte with no
generalisation gap, so the mechanism works; it is the economics that fail, and
they fail because a count-table lookup is too cheap for a decision to be worth
making about it.

Recommendation: **freeze the low-level branch and move to Step 3.** Two further
byte-level experiments would only re-measure known compression results; the
project's question is the runtime abstraction, and Steps 1, 2 and 2b have now
supplied what that design needs - a clear statement of which signals are cheap,
which are not, what a predictor must expose, and the empirical fact that the
default composition operator should be mixing rather than escalation. Carry the
"What this implies for the predictor interface" list into Step 4. Revisit
adaptive complexity only where the expensive predictor is genuinely expensive
relative to the gate, which is a neural or retrieval predictor, not an order-6
count table.

## Step 3: real decision benchmark

Steps 1, 2 and 2b all asked `P(next byte | context)`. Step 3 asks whether the
same predictor abstraction carries a *semantic* target, `P(intent | text)`,
without the predictor becoming a wrapper around a language model. The sub-step
sequence is 3a (dataset and licence), 3b (adapter), 3c (first predictor family),
3d (a second family behind the identical interface) and 3e (the comparison).

**3a and 3b are done and are not repeated here.** The dataset selection, the
licence discrepancy between the two distributions of CLINC150 and the reasons
AG News and 20 Newsgroups were dropped are in
[`docs/dataset-shortlist.md`](dataset-shortlist.md); the corpus record, checksum,
format and fetch instructions are in [`docs/datasets.md`](datasets.md). The
canonical adapter is `tinyai.datasets.load_clinc150`.

### Step 3c: the first semantic predictor family

#### Question

Can a deliberately small, CPU-only, stdlib predictor expose
`predict(text) -> DecisionResult` over all 150 CLINC150 intents, and is the
result useful enough that the abstraction is worth testing with a second
predictor family? This informs 3d and 3e; it cannot settle them.

#### Novelty, stated plainly

The predictor is a multinomial naive Bayes classifier over a bag of lower-cased
word counts with additive (Lidstone) smoothing. This is an established
technique, decades old, and this project claims no novelty for it whatsoever.
It was chosen as a baseline and a building block, for five reasons that are all
about fit rather than strength: it uses the same
`(count + alpha) / (total + alpha * size)` estimator as `tinyai.ngram`, so the
codebase stays stylistically coherent; it is stdlib-only and CPU-first, so it
cannot become an LLM wrapper by accident; it produces a full normalised
distribution over every class as a by-product, which the interface requires;
it has exactly one tunable, which keeps the validation discipline cheap; and its
stored state is explicit and countable. As in Step 2b, the research question is
whether such a technique can serve as an *implementation of a runtime
abstraction*, not whether the algorithm is new.

The character-trigram-plus-word overlap scheme in `tinyai.decision.DecisionModel`
was deliberately **not** reused. It scores text against the label *strings*
rather than against training data, which is what produced the misleading README
result recorded in the initial review, and repeating it here would have repeated
that mistake.

#### Setup

Dataset: CLINC150, `clinc/oos-eval` distribution of `data_full.json`, licence
CC BY 3.0 Unported. File 2,495,390 bytes, SHA-256
`36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0` (matching
`docs/datasets.md`). The official split is used unmodified: 15,000 train
(exactly 100 per label), 3,000 validation, 4,500 test, over 150 in-scope
intents. Mean query length on test is 8.34 word tokens.

**Scope limit, stated plainly:** the out-of-scope portions (`oos_train`,
`oos_val`, `oos_test`, 1,200 examples in total) are **excluded entirely** from
Step 3c. `docs/dataset-shortlist.md` allows this for the first baseline. This is
a declared limitation, not an omission: nothing below says anything about
out-of-scope detection, which is a large part of what CLINC150 exists to
measure.

Hardware: Apple M3, 8 cores, 17,179,869,184 bytes RAM, macOS-26.6-arm64.
Python 3.14.3, numpy 2.5.3, git commit `ff4763c`. Seed 20250921, recorded for
provenance only: nothing in this driver is stochastic, since fitting is a
deterministic count, selection is a deterministic argmax with a documented
tie-break, and prediction is deterministic.

Raw results: `results/semantic_benchmark-20260922T092710Z.json` (headline run),
with `-20260922T092717Z` an identical-configuration rerun and `-20260922T092731Z`
the pure-Python backend. Command: `python experiments/semantic_benchmark.py`.

#### Method

Definitions. **Accuracy** is the fraction of test queries whose top-1 label is
correct. **Macro-F1** is the unweighted mean of the per-label F1 scores over all
150 labels, with an undefined precision or recall (zero denominator) scored 0,
and with every declared label contributing to the mean even if it is never
predicted, so a model that ignores a class is penalised for it. Both are
implemented in `tinyai.semantic` with stdlib only; macro-F1 is verified against
a hand-computed four-label example in `tests/test_semantic.py`, including a
label that never appears, rather than assumed correct. **Model size** is the
in-memory sparse state (vocabulary strings plus the `(word, label)` count
dictionaries), measured with `sys.getsizeof` in the same way as
`tinyai.ngram.ConditionalCounts.size_bytes`; it is not a serialised size.
**Stored parameters** are reported two ways: the distinct `(word, label)` pairs
actually stored, and the dense `vocabulary x labels` table the model stands for.
The **calibration signal** is deliberately proportionate: the mean top-1
probability on correct test predictions against incorrect ones. It is not a
reliability diagram and not an expected calibration error, and it says nothing
about whether the absolute confidence matches the empirical accuracy.

Selection discipline, unchanged from Steps 1 to 2b. The vocabulary and all
class-conditional counts were fitted on **train only**. The smoothing alpha was
selected on **validation only**, over the grid
{0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0}, by highest validation accuracy
with ties broken towards the smaller value. The choice was then locked and
**test was scored once**. Nothing below was chosen on test.

Interface. The predictor exposes `fit(examples, labels)` and
`predict(text) -> DecisionResult`, reusing `tinyai.decision.DecisionResult`
unchanged rather than inventing a second result type.
`DecisionResult.probabilities` is a dict over all 150 labels summing to 1, which
is what makes macro-F1 and the calibration signal computable from the result
alone. The driver evaluates a **list** of named `(factory, grid)` families, so
the Step 3d family is one appended entry.

#### Results

Validation, used for selection only (accuracy and macro-F1 on 3,000 examples):

| alpha | validation accuracy | validation macro-F1 |
| --- | --- | --- |
| 0.001 | 0.8603 | 0.8578 |
| 0.01 | 0.8697 | 0.8675 |
| **0.05** | **0.8713** | **0.8689** |
| 0.1 | 0.8697 | 0.8670 |
| 0.25 | 0.8673 | 0.8640 |
| 0.5 | 0.8580 | 0.8541 |
| 1.0 | 0.8430 | 0.8382 |
| 2.0 | 0.8220 | 0.8162 |

Selected: **alpha = 0.05**. The curve is flat between 0.01 and 0.25 (a spread of
0.0040 in validation accuracy) and falls away above 0.5, so the choice is not
delicate.

Quality, with the locked alpha (test scored once, 4,500 examples):

| Split | Examples | Accuracy | Macro-F1 |
| --- | --- | --- | --- |
| Train | 15,000 | 0.9834 | 0.9834 |
| Validation | 3,000 | 0.8713 | 0.8689 |
| **Test** | **4,500** | **0.8751** | **0.8742** |
| Random baseline (1/150) | 4,500 | 0.0067 | not computed |
| Majority class (`accept_reservations`, chosen on train) | 4,500 | 0.0067 | 0.0001 |

Test accuracy 0.8751 is 3,938 correct of 4,500. A uniform random predictor's
macro-F1 depends on the draw and was not computed analytically, so only its
accuracy is given.

Resources:

| Metric | Value |
| --- | --- |
| Training time (fit on 15,000 examples) | 0.0295 s |
| Model size, sparse state | 1,183,174 bytes (1.13 MiB) |
| Dense numpy log-probability matrix | 6,066,000 bytes (5.78 MiB) |
| Vocabulary | 5,055 words |
| Stored `(word, label)` entries | 20,637 |
| Dense parameter count (5,055 x 150) | 758,250 |
| Peak RSS, whole process | 221,724,672 bytes (211.4 MiB) |
| Cold inference (first call after fit) | 79.00 us/query |
| Warm inference (mean of 500 single calls) | 45.87 us/query |
| Batch (4,500 queries back to back) | 45.38 us/query, 22,036 queries/s |
| Pure-Python backend, warm | 188.00 us/query (4.1x the numpy path) |

Calibration signal (test):

| Group | Count | Mean top-1 probability |
| --- | --- | --- |
| Correct | 3,938 | 0.9547 |
| Incorrect | 562 | 0.6588 |
| Separation | | 0.2959 |

Reproducibility. An identical-configuration rerun reproduced the selected alpha,
the vocabulary size, the stored-entry count, the model size and every accuracy,
macro-F1 and confidence value **exactly**. Training time varied by about 3.3 per
cent and warm latency by about 0.5 per cent between the two runs. The
pure-Python backend produced test accuracy 0.8751111111111111 and macro-F1
0.8742194560097225, identical to the numpy backend to full stored precision, and
selected the same alpha; it is 4.1x slower per warm query.

#### Discussion

*Observation.* The predictor reaches 0.8751 accuracy and 0.8742 macro-F1 on a
150-way classification task with 100 training examples per class, at 1.13 MiB of
stored state, 0.03 s of training and 46 us per query on one CPU core. Accuracy
and macro-F1 are within 0.0009 of each other, which is what a class-balanced
test split and a model that does not collapse onto a few classes should produce.
The train-to-test gap is 10.83 percentage points. Errors are concentrated:
20 of the 150 labels have no test error at all, while 9 labels get at least 10
of their 30 test queries wrong. The largest confusion pairs are semantic near-
synonyms rather than noise, led by `rewards_balance` predicted as
`redeem_rewards` (13 of 30), `traffic` as `directions` (9), and
`pay_bill` as `bill_due` and `calendar` as `calendar_update` (6 each). The
out-of-vocabulary token rate on test is 2.43 per cent, and 3 of the 4,500 test
queries consist entirely of unseen words.

*Interpretation.* On its own terms this is a decent result rather than an
impressive one, and both halves of that matter. It is 131x the random and
majority-class baselines, which is the only comparison this session actually
measured, so the task is clearly being solved rather than guessed. But 12.5 per
cent of queries are still wrong, the errors sit exactly where a bag of words
should struggle (pairs of intents that share almost all of their vocabulary and
differ by word order or by one discriminating verb), and the 10.83-point
train-to-test gap says the model is partly memorising a 5,055-word vocabulary
rather than generalising. **PENDING:** published CLINC150 in-scope accuracy
figures for stronger models were not looked up or verified in this session, so
no claim is made here about how far off the state of the art this is. That
comparison is worth making in 3e and should be cited, not recalled.

The interface held. `DecisionResult` was reused unchanged; a 150-entry
probability dict summing to 1 fell out of the model rather than having to be
constructed; and the driver never needed to know what was behind `predict`. The
confidence separation of 0.2959 means the top-1 probability carries usable
information about correctness, which is what a runtime would need if it were
ever to gate or escalate on this predictor. None of that is evidence that the
abstraction *generalises*, because one family cannot distinguish "this is a good
interface" from "this interface is a description of naive Bayes". That is
exactly what 3d exists to test.

#### Caveats and limitations

- **Out-of-scope queries are excluded entirely.** The 1,200 `oos_*` examples
  were not fitted on and not scored. Nothing here measures out-of-scope
  detection, and the reported confidence separation is between correct and
  incorrect *in-scope* predictions only.
- **One predictor family.** 3d and 3e are not attempted. No claim about the
  abstraction generalising can be made from this section.
- **Model size is an in-memory measurement**, not a serialised size, and it uses
  `sys.getsizeof`, which counts container overhead but not shared small integer
  objects. The dense matrix size is exact; the sparse figure is approximate.
- **Peak RSS is process-wide** and includes the interpreter, numpy and the
  loaded JSON dataset. It is an upper bound on the predictor's own cost, not an
  attribution to it.
- **Timings have no error bars.** Two runs differed by about 3.3 per cent on
  training time. This is the same gap flagged in Steps 2 and 2b and is still
  open.
- **The calibration signal is deliberately minimal.** Mean confidence on correct
  against incorrect is not a reliability diagram and not an expected calibration
  error. It shows separation, not calibration.
- **Unknown words are skipped**, not smoothed against an extended vocabulary.
  This is the ordinary choice and is stated rather than hidden; at a 2.43 per
  cent out-of-vocabulary rate it is unlikely to matter much, but it was not
  ablated.
- **Only one tokenisation was tried.** No stop-word list, no stemming, no
  sub-word units, no bigrams. Tokenisation is a representation choice, which
  this project treats as a variable, and it was held fixed here.
- **The alpha grid is finite** and was not refined around the optimum.
- **The test split was scored once**, as designed, but this section reports
  train and validation scores alongside it; those were computed with the already
  locked alpha and did not influence any choice.

#### Conclusion: partial, and explicitly incomplete

Step 3c delivers what it set out to: a semantic predictor that is small,
CPU-only, stdlib-only, deterministic and demonstrably not an LLM wrapper, behind
`predict(text) -> DecisionResult` with a full 150-label distribution, reaching
0.8751 accuracy and 0.8742 macro-F1 on the CLINC150 test split against a 0.0067
random and majority-class baseline, in 1.13 MiB and 46 us per query.

**This is a partial conclusion and cannot be more.** Step 3d (a second predictor
family behind the identical interface) and Step 3e (the comparison of quality,
memory, CPU and model size across families, plus the question of whether the
interface itself had to change to admit the second family) are **PENDING** and
were not attempted. The abstraction test is the comparison, not this section: a
single predictor family behind an interface proves only that the interface can
describe that one family. Until a structurally different predictor is fitted
behind the same `fit`/`predict` shape without the driver changing, **no claim
that the predictor abstraction generalises from `P(next byte | context)` to
`P(intent | text)` is supported by this project.**

Recommendation: proceed to 3d, and choose a second family that is genuinely
structurally different from a count table (a nearest-centroid or linear model
over the same tokens, or a small learned classifier), so that the interface is
put under real strain rather than being handed a second variant of the same
thing. Look up and cite published CLINC150 accuracy figures in 3e so the
quality number has an external reference point.

### Step 3d: a second predictor family

#### Question

Does the `fit(examples, labels)` / `predict(text) -> DecisionResult` interface,
built in 3c around a naive Bayes count table, hold **unmodified** for a second
predictor family working on a genuinely different principle? 3c's conclusion
said plainly that one family behind an interface proves only that the interface
can describe that one family. This section adds the second family and reports
its standalone numbers. It does not compare the two.

#### Novelty, stated plainly

The second family is multinomial (softmax) logistic regression over a bag of
word counts, trained by gradient descent. This is an established technique,
decades old, and this project claims no novelty for it whatsoever. It is a
baseline and a building block, exactly as naive Bayes was in 3c. The research
question is the interface, not the algorithm.

#### Why this family, and not another count model

The design constraint from 3c was that the second family must be structurally
different from a count table, so that the interface is put under real strain
rather than handed a second variant of the same thing. Softmax regression was
chosen because almost everything about it is a different shape from naive
Bayes, while the *feature representation is held identical*:

| Axis | 3c naive Bayes | 3d softmax regression |
| --- | --- | --- |
| Training | one counting pass, closed form | iterative full-batch gradient descent |
| Objective | none (counts are the estimate) | regularised cross-entropy, minimised |
| Stopping | not applicable | convergence tolerance or iteration cap |
| Model type | generative, estimates `P(w given c)` | discriminative, never estimates `P(w given c)` |
| Stored state | sparse integer `(word, label)` counts | dense real-valued `vocabulary x labels` matrix plus an intercept |
| Tunable | smoothing alpha (a prior strength) | L2 penalty (a weight-norm penalty) |
| Failure modes | over-smoothing | non-convergence, step size, divergence |
| Dependencies | stdlib only | requires numpy |

A nearest-centroid model was the other candidate allowed by 3c's
recommendation. It was rejected because it has no training loop at all: it is
another single pass that summarises the same counts, so it would have exercised
the interface less, not more. The whole point of 3d is the strain.

#### Setup

Dataset, split, licence, hardware and the exclusion of the `oos_*` portions are
exactly as in 3c and are not repeated here; see the 3c Setup above. The same
`data_full.json`, the same official 15,000 / 3,000 / 4,500 split over 150
in-scope intents, the same scope limit (out-of-scope detection is not measured).

**Feature representation is deliberately identical to 3c.** The same
`tinyai.semantic.tokenise`, the same bag of word counts, the same vocabulary
built from **train only** in first-seen order with no pruning and no minimum
document frequency, and the same treatment of out-of-vocabulary tokens at
prediction time (skipped). No TF-IDF, no n-grams, no sub-word units, no
stop-word list, no row normalisation. This is a deliberate constraint so that
3e can attribute any quality difference to the algorithm rather than to the
tokenisation. A test (`test_softmax_uses_the_same_tokeniser_as_naive_bayes`)
asserts the two families derive the same vocabulary from the same data, so the
constraint is checked rather than assumed.

**Dependency, stated plainly.** Unlike the 3c baseline, this family **requires
numpy** and has no pure-Python reference path. numpy remains an optional
dependency (the `experiments` extra), never a core one, so this is an
experiments-only predictor. It raises a clear error when numpy is missing or
when `use_numpy=False` is requested, rather than silently degrading. This is a
real asymmetry between the two families and 3e should account for it.

#### Method

Model. `scores(x) = W^T x + b`, `P(c | x) = softmax(scores(x))`, with `W` of
shape `(vocabulary, labels)` and `b` one intercept per label. The objective
minimised is the mean cross-entropy over training examples plus
`(l2 / 2)` times the sum of squared entries of `W`; the intercept is not
regularised, which is the ordinary convention.

Training procedure, and why it is deterministic. There is no randomness in this
predictor at all:

- `W` and `b` are initialised to **zeros**, not to random values;
- training is **full batch**, so there is no shuffling and no mini-batch order;
- the step size, the momentum coefficient and the iteration cap are fixed
  constants;
- the stopping rule is a deterministic test on the objective: stop when the
  objective's improvement falls below `tolerance` times the previous objective,
  or when the iteration cap is reached.

No seed is consumed anywhere, so there is no seed to record for this family.
The only remaining source of run-to-run variation is floating-point summation
order inside BLAS, which was checked empirically by an identical rerun rather
than assumed away (see Reproducibility below).

Constants fixed on training loss only. Learning rate 2.0, momentum 0.9,
iteration cap 300, tolerance 1e-7. These were chosen in a short pilot that
looked **only at the training objective** on the train split, never at
validation or test accuracy, under a single criterion: that the objective fall
monotonically. Momentum is not cosmetic: in the pilot, 300 full-batch gradient
steps without momentum reached a training loss of 2.2559, against 0.2626 with
momentum at the same step count. Reporting this plainly because fixing four
constants and tuning one is a weaker discipline than tuning all five, and the
reader should be able to see exactly where the line was drawn.

Selection discipline, unchanged from 3c. Weights fitted on **train only**. The
single tunable, the L2 strength, selected on **validation only**, over the grid
{0, 1e-6, 1e-5, 1e-4, 1e-3}, by highest validation accuracy with ties broken
towards the smaller value (the driver's existing rule, unchanged). The choice
was then locked and **test was scored once**.

Metric definitions are 3c's, reused rather than redefined: `accuracy`,
`macro_f1` and `confidence_summary` are the same functions from
`tinyai.semantic`, not reimplemented for this family.

#### Results

Raw results: `results/semantic_benchmark-20260922T095455Z.json` (headline run),
written by the existing driver, which covers both families in one file.
Command: `python experiments/semantic_benchmark.py`. Hardware and runtime as
recorded in that file: Apple M3, 8 cores, 17,179,869,184 bytes RAM,
macOS-26.6-arm64, Python 3.14.3, numpy 2.5.3, git commit `4b9a318`.

Validation, used for selection only (3,000 examples):

| L2 | validation accuracy | validation macro-F1 |
| --- | --- | --- |
| **0** | **0.8793** | **0.8794** |
| 1e-6 | 0.8793 | 0.8794 |
| 1e-5 | 0.8783 | 0.8785 |
| 1e-4 | 0.8770 | 0.8773 |
| 1e-3 | 0.8250 | 0.8241 |

Selected: **L2 = 0**, that is, no explicit regularisation. L2 = 0 and L2 = 1e-6
tie to the precision stored (both 0.8793333333333333 accuracy and
0.8794207756889999 macro-F1), and the driver's existing tie-break towards the
smaller value picked 0. Observation worth flagging: the explicit regulariser
did not earn its place on this dataset. The iteration cap is itself an implicit
regulariser (early stopping), so "no L2" does not mean "unregularised
training"; it means the penalty term added nothing on top of the cap.

Quality, with the locked L2 (test scored once, 4,500 examples):

| Split | Examples | Accuracy | Macro-F1 |
| --- | --- | --- | --- |
| Train | 15,000 | 0.9779 | 0.9779 |
| Validation | 3,000 | 0.8793 | 0.8794 |
| **Test** | **4,500** | **0.8896** | **0.8893** |
| Random baseline (1/150) | 4,500 | 0.0067 | not computed |
| Majority class (`accept_reservations`, chosen on train) | 4,500 | 0.0067 | 0.0001 |

Test accuracy to full stored precision is 0.8895555555555555 and macro-F1
0.8893169830917956. The train-to-test gap is 8.83 percentage points.

Resources:

| Metric | Value |
| --- | --- |
| Training time (fit on 15,000 examples) | 49.2923 s |
| Model size, dense state | 6,417,158 bytes (6.12 MiB) |
| Dense weight matrix alone | 6,066,000 bytes (5.78 MiB) |
| Vocabulary | 5,055 words |
| Stored parameters (5,055 x 150 weights + 150 intercepts) | 758,400 |
| Dense parameter count (5,055 x 150) | 758,250 |
| Peak RSS, whole process, after this family | 935,116,800 bytes (891.8 MiB) |
| Cold inference (first call after fit) | 312.54 us/query |
| Warm inference (mean of 500 single calls) | 43.24 us/query |
| Batch (4,500 queries back to back) | 42.48 us/query, 23,539 queries/s |

**The training time is 49.29 s and is reported here without minimising it.** It
is roughly three orders of magnitude more than the 3c baseline's fit, which is
the expected consequence of replacing one counting pass with hundreds of
full-batch gradient steps over a dense 15,000 x 5,055 design matrix. It is a
real cost of this family, not a measurement artefact. The peak RSS figure is
likewise inflated by that dense training matrix, which is a **training-time**
cost: inference touches only the weight matrix.

Model size is reported honestly as a **dense** structure, unlike 3c's sparse
count state. Nothing is omitted as zero, because gradient descent leaves
essentially every weight non-zero, so 758,250 weights plus 150 intercepts are
all genuinely stored. The 6,066,000-byte figure for the weight matrix is exact
(`ndarray.nbytes`) rather than approximate.

Calibration signal (test):

| Group | Mean top-1 probability |
| --- | --- |
| Correct | 0.8393 |
| Incorrect | 0.3880 |
| Separation | 0.4513 |

Training diagnostics. The driver's per-family record has no slot for these, so
they were measured separately (`BagOfWordsSoftmaxRegression.iterations_run`,
`.converged` and `.loss_history` on a fit over the same train split):

| L2 | Iterations run | Converged | First objective | Final objective |
| --- | --- | --- | --- | --- |
| **0** | **300** | **no (hit the cap)** | 5.0106 | 0.2006 |
| 1e-6 | 300 | no (hit the cap) | 5.0106 | 0.2070 |
| 1e-5 | 300 | no (hit the cap) | 5.0106 | 0.2626 |
| 1e-4 | 300 | no (hit the cap) | 5.0106 | 0.6775 |
| 1e-3 | 210 | yes | 5.0106 | 2.2357 |

**At the selected L2 = 0, training did not converge: it stopped on the
300-iteration cap with the objective still falling.** This is stated plainly
because it materially qualifies every number above. The reported accuracy is
the accuracy of a deliberately capped optimisation, not of a converged softmax
regression, and a higher cap would very likely have changed it. The objective
fell monotonically at every step on the full training split for all five L2
values, so there is no sign of divergence or of too large a step size; the run
was simply stopped early. Only the strongest penalty (1e-3) converged, and it
converged to a much worse objective and the worst validation accuracy.

Reproducibility. An identical-configuration rerun
(`results/semantic_benchmark-20260922T100209Z.json`) reproduced the selected L2,
the vocabulary size, the stored-parameter counts, the model size, the dense
matrix size, and **every** accuracy, macro-F1 and confidence value on all three
splits and all five grid points **bit-for-bit identically**. This was verified
by a field-by-field programmatic diff: 32 non-timing values checked,
0 differences. The BLAS summation-order risk flagged in the Method did not
materialise on this machine. Timings did vary, and by more than in 3c: training
time differed by 18.34 per cent (49.29 s against 58.33 s) and batch throughput
by 27.26 per cent, while warm per-query latency differed by only 0.35 per cent.
The large training-time spread is worth noting as a measurement caveat in its
own right.

For reference only, and explicitly **not** a comparison, 3c's naive Bayes
numbers from the same run: test accuracy 0.8751, macro-F1 0.8742, training
0.0297 s, model size 1,183,174 bytes, warm latency 45.58 us/query, confidence
separation 0.2959. Which family is preferable, on which axis, and at what cost,
is Step 3e's question and is not answered here.

#### What the interface actually required

This is the part 3d exists to answer, and it is reported before the quality
numbers because it is the research question.

`tinyai.decision.DecisionResult` was reused unchanged, for the second time. The
150-entry probability distribution summing to 1 fell out of the softmax
directly, as it fell out of the naive Bayes posterior, so no result type, no
normalisation helper and no adapter was added. `accuracy`, `macro_f1` and
`confidence_summary` were reused unmodified. `tinyai.semantic.tokenise` was
reused unmodified.

The driver changed by **one import line and one appended `Family` entry**. Its
evaluation logic - `evaluate_family`, `score_split`, `measure_latency`,
`reference_baselines`, the selection argmax, the JSON payload construction -
was not touched at all. Two metadata strings were corrected because they would
otherwise have asserted in the raw results file that 3d had not been attempted,
which was no longer true; those are string constants in the output record, not
logic. That is the whole diff.

Two honest qualifications, because "the interface held" is the claim most worth
attacking:

- **The interface is wider than `fit`/`predict`.** The driver also reads
  `training_examples`, `vocabulary_size`, `stored_entries`,
  `dense_parameter_count`, `size_bytes()` and `dense_matrix_bytes()` off the
  predictor. The second family had to supply all six. They were supplyable, and
  two of them (`stored_entries`, `dense_matrix_bytes`) mean something
  materially different for a dense weight matrix than for a sparse count table,
  which is recorded in the class docstring and in the Results table rather than
  papered over. So the abstraction that actually held is "a fitted predictor
  that can describe its own size and parameter count", which is a larger
  contract than `fit`/`predict` alone. 3e should judge whether that larger
  contract is the right one.
- **The interface has no slot for family-specific training diagnostics.**
  Softmax regression has an iteration count, a convergence flag and a loss
  history; naive Bayes has none of these, and the driver's per-family record has
  nowhere to put them. They were therefore measured in a separate one-off script
  and are reported below, and the driver was deliberately **not** extended to
  carry them. This is the one place the interface showed strain. It is recorded
  as an open question for 3e rather than fixed here.

#### Caveats and limitations

- **Everything 3c caveated still applies**: `oos_*` excluded entirely, so
  nothing here measures out-of-scope detection; model size is an in-memory
  measurement, not a serialised size; peak RSS is process-wide and includes the
  interpreter, numpy and the loaded dataset, so it is an upper bound rather than
  an attribution; timings have no error bars; the calibration signal is mean
  confidence on correct against incorrect, which shows separation and not
  calibration; only one tokenisation was tried.
- **Four constants were fixed, one was tuned.** Learning rate, momentum,
  iteration cap and tolerance were fixed from a train-loss-only pilot; only the
  L2 strength went through the validation grid. A fuller study would tune the
  optimiser too. This is a weaker discipline than 3c's, where the single
  tunable *was* the whole model, and it is stated rather than hidden.
- **The L2 grid is coarse** (five points, decade-spaced) and was not refined
  around the optimum, and the grid's best value sat at its own edge (L2 = 0),
  which usually means the grid should have been extended rather than trusted.
  Here it cannot be extended downwards, since 0 is no penalty at all, but that
  is a sign the penalty was the wrong tunable to spend the budget on.
- **Training did not converge at the selected L2.** It stopped on the
  300-iteration cap with the objective still falling. Every quality number for
  this family is therefore a capped-optimisation number. The cap was fixed in
  advance on training loss only and was not raised after seeing the result,
  which keeps the discipline intact but leaves the family under-trained.
- **Training time varied by 18.34 per cent between two identical runs**, a much
  wider spread than the 3.3 per cent seen in 3c, so the 49.29 s figure should be
  read as an order of magnitude rather than a precise cost.
- **The stopping rule keeps the last weights, not the best ones.** When
  training stops because momentum has overshot and the objective ticked up, the
  weights retained are the post-overshoot ones rather than the previous, very
  slightly better iterate. On the tiny test fixture the difference in the
  objective is about 6e-6. No best-iterate checkpointing was implemented; this
  is a deliberate simplification, stated rather than hidden.
- **This family requires numpy**, unlike the 3c baseline, so the two families
  are not equally deployable. 3e must account for this rather than comparing
  quality alone.
- **The two families' `model_size_bytes` are not like for like.** 3c's figure
  measures a sparse structure approximately, with `sys.getsizeof`; this one is a
  genuinely dense array whose size is exact. Both are stated; neither should be
  quoted as a clean comparison without saying which is which.
- **Peak RSS here includes a dense training design matrix** materialised over
  the whole training split. That is a training-time cost, not an inference-time
  one, and the two should not be conflated.
- **The test split was scored once**, as designed; train and validation scores
  are reported alongside it but were computed with the already locked L2 and
  influenced no choice.

#### Conclusion: the interface held, and the comparison is still not done

A structurally different second predictor family - discriminatively trained,
iteratively optimised, densely parameterised, numpy-dependent - was fitted
behind the identical `fit(examples, labels)` /
`predict(text) -> DecisionResult` shape. `DecisionResult` was reused unchanged,
the metric functions were reused unchanged, the tokeniser was reused unchanged,
and the benchmark driver's evaluation logic did not change: the family was one
import and one appended list entry. On that evidence the Step 3 interface is an
abstraction over more than one algorithm, with the two qualifications recorded
above (the contract is wider than `fit`/`predict`, and it has no slot for
training diagnostics).

**The cross-family comparison is deliberately not written here.** Which family
is better, on which axis, at what resource cost; how either compares to
published CLINC150 figures; and the overall Step 3 conclusion about whether the
predictor abstraction generalises from `P(next byte | context)` to
`P(intent | text)` are all **Step 3e**, and are **PENDING**. This section
juxtaposes its own numbers with 3c's for convenience only and draws no
conclusion from the juxtaposition. As 3c deferred to 3d, 3d defers to 3e.

### Step 3e: comparison and conclusion

#### Two questions, deliberately kept apart

Everything below separates two claims that are easy to blur together, and that
this section refuses to let stand in for one another:

- **Abstraction validity.** Can materially different predictor implementations
  be plugged into the same runtime and evaluation contract without that contract
  changing? This is the Step 3 research question. 3d already produced the
  evidence: a generative sparse count table and a discriminatively trained dense
  weight matrix were both fitted and scored through one `fit`/`predict` shape,
  and the benchmark driver changed by one import line and one appended list
  entry.
- **Predictor quality.** How well does a particular implementation score on this
  benchmark? This is a separate and much weaker claim. It is about two specific
  algorithms, on one dataset, under one tokenisation, with out-of-scope queries
  excluded entirely. It says nothing about the abstraction.

A quality number is not evidence for the abstraction, and the abstraction
holding is not evidence that either predictor is good. The Step 3 conclusion
below is built from the first kind of evidence only.

#### First: were 3d's quality numbers capped-early or near-converged?

3d locked `l2 = 0` on validation and then reported test quality for a fit that
**stopped on the 300-iteration cap with the objective still falling**. Before
any comparison could honestly treat those figures as "the model's performance",
that had to be settled, because a capped optimisation and a converged one are
different models.

`experiments/semantic_convergence_check.py` refits the **already-locked**
configuration - the same `l2 = 0`, the same learning rate 2.0, momentum 0.9 and
tolerance 1e-7 - at a ten-times-higher cap of 3,000 iterations, scores the test
split once, and then refits at the original 300-iteration cap in the same
process on the same machine so the two are directly comparable. **This is a
diagnostic rerun of one already-chosen configuration, not a new selection:** the
validation grid is not re-run and `l2 = 0` is not re-chosen. The cap of 3,000
was fixed as a budget rather than "however long convergence takes", because the
unregularised cross-entropy objective on these features has no finite minimiser
and might never satisfy the tolerance. Stated plainly: this cap was raised
**after** seeing 3d's convergence diagnostic. It was raised on the basis of the
training objective, never on a test score, and test was scored once per
configuration, but it is a knob turned after the fact and is labelled as such
rather than folded into the locked protocol.

Raw results: `results/semantic_convergence_check-20260922T101856Z.json`. Same
corpus SHA-256 `36923c...d56e0`, same Apple M3 / macOS-26.6-arm64 / Python
3.14.3 / numpy 2.5.3, git commit `7f394bb`.

| | Cap 300 (3d's locked configuration) | Cap 3,000 (diagnostic refit) |
| --- | --- | --- |
| Iterations run | 300 | 3,000 |
| Converged | **no (hit the cap)** | **no (hit the cap)** |
| First training objective | 5.0106 | 5.0106 |
| Final training objective | 0.2006 | 0.0211 |
| Objective improvement at the last step | 5.818e-4 | 6.918e-6 |
| Test accuracy | 0.8896 | **0.9056** |
| Test macro-F1 | 0.8893 | **0.9055** |
| Test errors (of 4,500) | 497 | 425 |
| Training time | 49.7417 s | 502.5820 s |

**The convergence check materially changed 3d's quality numbers.** Test accuracy
rose by 0.0160 (1.60 percentage points, 0.8896 to 0.9056) and macro-F1 by 0.0162
(0.8893 to 0.9055), cutting test errors from 497 to 425, a 14.5 per cent
reduction. The final training objective fell by a factor of 9.49 (0.2006 to
0.0211). So 3d's figures were **capped-early, not near-converged**, and 3d was
right to flag them as capped-optimisation numbers rather than presenting them as
the family's performance.

Two further findings, both recorded because they matter more than the headline:

- **Ten times the iteration budget still did not converge.** At iteration 3,000
  the objective was still falling by 6.918e-6 per step, roughly 69 times the
  1e-7 tolerance the stopping rule tests against. The trajectory is flattening -
  the per-step improvement is about 84 times smaller than at iteration 300 - but
  "train it for longer" has no natural stopping point here, which is what an
  unregularised cross-entropy objective on near-separable bag-of-words features
  should be expected to do. **No converged number for this family exists in this
  project, at any cap tried.**
- **Longer training made the model more confident about its mistakes.** Mean
  top-1 confidence on correct predictions rose from 0.8393 to 0.9307, but on
  *incorrect* predictions it rose further in relative terms, from 0.3880 to
  0.5465, so the confidence separation **fell** from 0.4513 to 0.3843. A runtime
  that gated or escalated on this predictor's confidence would get a slightly
  worse signal from the better-fitted model. This is a directly relevant
  observation for Step 4's `uncertainty` question and was not anticipated.

Reproducibility, as a by-product: the 300-iteration refit reproduced 3d's
benchmark test accuracy and macro-F1 **bit-for-bit** (0.8895555555555555 and
0.8893169830917956), from a different script, at a different git commit, in a
different process. Its first and final objectives also reproduce 3d's separately
measured 5.0106 and 0.2006. That is independent confirmation of 3d's headline
figures.

**How the rest of this section uses these numbers.** The locked, protocol-clean
figure for the 3d family remains **0.8896**; the 3,000-iteration figure
**0.9056** is a diagnostic, reported alongside it and never substituted for it.
Both appear in the comparison table, clearly labelled. The direction of the
quality comparison is unchanged by the check - softmax regression scored higher
than naive Bayes at both caps - but its magnitude was understated by roughly a
factor of two, and its cost was understated by an order of magnitude.

#### 1. Quality and cost comparison (predictor quality only)

All 3c and 3d figures come from the **same benchmark run**,
`results/semantic_benchmark-20260922T095455Z.json` (git commit `4b9a318`), so
the two families were measured on the same machine in the same process; the 3c
latency figures therefore differ very slightly from those quoted in the 3c
section above, which came from that section's own earlier run. The cap-3,000
column comes from `results/semantic_convergence_check-20260922T101856Z.json`.

| Metric | 3c naive Bayes (alpha = 0.05) | 3d softmax regression, cap 300 (locked) | 3e diagnostic, cap 3,000 |
| --- | --- | --- | --- |
| Test accuracy | 0.8751 | 0.8896 | 0.9056 |
| Test macro-F1 | 0.8742 | 0.8893 | 0.9055 |
| Test errors (of 4,500) | 562 | 497 | 425 |
| Training time | **0.0297 s** | 49.2923 s | 502.5820 s |
| Cold inference | 70.88 us/query | 312.54 us/query | not measured |
| Warm inference | 45.58 us/query | **43.24 us/query** | not measured |
| Batch throughput | 21,834 queries/s | **23,539 queries/s** | not measured |
| Model size (in-memory state) | **1,183,174 B (1.13 MiB)** | 6,417,158 B (6.12 MiB) | 6,417,158 B (6.12 MiB) |
| Dense matrix bytes | 6,066,000 (optional accelerator) | 6,066,000 (the model itself) | 6,066,000 (the model itself) |
| Stored entries | **20,637** sparse `(word, label)` counts | 758,400 dense parameters | 758,400 dense parameters |
| Dense parameter count (5,055 x 150) | 758,250 | 758,250 | 758,250 |
| Vocabulary | 5,055 | 5,055 | 5,055 |
| Dependency | **stdlib only** (numpy optional) | requires numpy | requires numpy |
| Mean confidence, correct | 0.9547 | 0.8393 | 0.9307 |
| Mean confidence, incorrect | 0.6588 | 0.3880 | 0.5465 |
| Confidence separation | 0.2959 | **0.4513** | 0.3843 |
| Peak RSS after this family | 219,856,896 B (210 MiB) | 935,116,800 B (892 MiB) | see note |

Notes on the table. **Peak RSS** is process-wide and monotonic, so it is an
upper bound and not an attribution to the predictor; the convergence-check
script ran both of its fits in one process, so its peaks (768,360,448 B after
the 3,000-iteration fit, 798,932,992 B after the 300-iteration fit that followed
it) cannot be attributed per configuration and are deliberately not given a
column. **Latency was not measured** in the convergence check, which times
training and scores test once rather than repeating the driver's cold, warm and
batch protocol; the latency rows are benchmark-run figures only. **Model size is
not like for like** between the families: 3c's is an approximate `sys.getsizeof`
measurement of a sparse structure, 3d's is an exact `ndarray.nbytes` figure for
a genuinely dense array. **Dense matrix bytes are the same number for a
different reason** in each column: for naive Bayes it is an optional numpy
accelerator that is absent (0 bytes) on the stdlib path, for softmax regression
it is the model.

What the numbers say, as a narrow quality finding:

- **Quality.** Softmax regression is better on this dataset, by 0.0144 accuracy
  at the locked cap and by 0.0304 at the 3,000-iteration cap (macro-F1: 0.0151
  and 0.0313). Both are real but small: the better model still gets 425 of 4,500
  test queries wrong.
- **Training cost.** This is where the families are not close. Naive Bayes fits
  in 0.0297 s; softmax regression takes 1,657 times longer at the locked cap and
  16,899 times longer at the diagnostic cap. Buying 3.04 accuracy points cost
  roughly four orders of magnitude in training time.
- **Inference cost is effectively a tie**, and mildly favours softmax regression
  warm (43.24 against 45.58 us/query, 5 per cent). Naive Bayes is 4.4 times
  faster cold, which matters for a short-lived process. Both are tens of
  microseconds on one CPU core.
- **Deployment cost favours naive Bayes clearly**: 5.4 times smaller in memory,
  36.7 times fewer stored numbers, and **stdlib only**. The numpy requirement is
  a categorical rather than a quantitative difference: softmax regression is an
  experiments-only predictor in this project, because numpy is in the optional
  `experiments` extra and is never a core dependency.
- **Confidence behaviour differs in a way neither family's accuracy shows.**
  Naive Bayes is very confident overall (0.9547 on correct answers) with modest
  separation (0.2959); the capped softmax model is less confident overall but
  separates best (0.4513); training it longer raises both confidences and
  *reduces* separation to 0.3843.

Overall, on this benchmark, **there is no dominating predictor.** Softmax
regression wins on accuracy and macro-F1 and ties on warm inference; naive Bayes
wins on training time, model size, stored parameters, cold latency and
deployability, by wide margins. Which is preferable depends entirely on which
cost the caller is paying - which is itself an argument for the runtime
abstraction, since that is exactly the choice a resource-aware runtime would
want to make.

#### 2. Interface strain, in three tiers

3d asked what the interface actually required. 3e sorts that evidence into three
tiers, because "the interface held" is true of the first two and false of the
third, and collapsing them would overstate the result. Nothing in this
subsection is new evidence: it is 3c's and 3d's own records, sorted, plus what
this section's own convergence check ran into.

**Tier 1, the core predictor contract.** `fit(examples, labels)` and
`predict(text) -> DecisionResult`. **This held without qualification.** Both
families implement exactly these two methods with the same signatures.
`tinyai.decision.DecisionResult` was reused unchanged for both, the same result
type the byte-prediction work uses; the 150-entry probability distribution
summing to 1 fell out of the naive Bayes posterior and out of the softmax
directly, so no result type, no normalisation helper and no adapter was added.
`accuracy`, `macro_f1` and `confidence_summary` were reused unmodified across
both families, as was `tinyai.semantic.tokenise`. The driver's `score_split`,
`measure_latency`, `reference_baselines`, selection argmax and JSON payload
construction were not touched when the second family arrived.

**Tier 2, runtime and evaluation metadata.** The driver reads six introspection
properties off whatever it is handed: `training_examples`, `vocabulary_size`,
`stored_entries`, `dense_parameter_count`, `size_bytes()` and
`dense_matrix_bytes()`. **These held too - the second family supplied all six -
but with the qualification 3d raised and this section keeps.** Two of them mean
something structurally different for a dense model than for a sparse one.
`stored_entries` counts distinct non-zero `(word, label)` pairs for naive Bayes
(20,637) and *every* parameter for softmax regression (758,400), because
gradient descent leaves essentially no weight at zero; both figures are honest
but they are not measuring the same thing, and the 36.7x ratio in the table
above is therefore a ratio between two different definitions.
`dense_matrix_bytes()` is an optional accelerator artefact for naive Bayes,
reporting 0 on the stdlib path, and is the model itself for softmax regression,
even though both report 6,066,000 bytes here for the same `5,055 x 150` shape.
So the contract that actually held is wider than `fit`/`predict`: it is "a
fitted predictor that can describe its own size and parameter count", and two of
its six fields carry family-dependent meaning that only the prose records.

**Tier 3, training diagnostics.** `iterations_run`, `converged` and
`loss_history`. **This is the one place where the strain was real.** They are
not part of the shared interface at all. Naive Bayes has no analogue of any of
them, and the driver's per-family record has no slot for them - checked against
the raw results file rather than assumed: no field named `iterations_run`,
`converged` or `loss_history` exists in either family record of
`results/semantic_benchmark-20260922T095455Z.json`. In 3d they were therefore
measured outside the driver in a separate one-off script. In 3e the same thing
happened again: the convergence check is a second separate script, for the same
reason. The single most consequential qualification on 3d's headline number -
that training never converged, and that the number moves by 1.60 accuracy points
when the cap is lifted - was invisible to the benchmark driver and had to be
carried in prose, twice.

**The recommendation is deliberately NOT to redesign the interface now to fix
this, and no new API is proposed here.** The gap is documented, not designed
away. Two predictor families are a thin basis for inventing a diagnostics
protocol: anything designed now would be shaped by softmax regression's
particular notion of "iteration" and "convergence", which a nearest-centroid
model, a sequence model or a tree ensemble would not share, and the project
would be formalising one implementation's guess. Step 4 (interface extraction)
is still **PENDING** and is the right place for it. What 3e contributes is
evidence for it to design from: two concrete, recorded instances of a diagnostic
that changed how a result must be read and had nowhere to live.

#### 3. Published CLINC150 figures: context, not a benchmark result

**This is not a like-for-like comparison and must not be read as a scoreboard
position.** It is included because 3c recommended an external reference point
and flagged its citation as not independently verified.

The citation is now verified from a fetched source. Stefan Larson, Anish
Mahendran, Joseph J. Peper, Christopher Clarke, Andrew Lee, Parker Hill,
Jonathan K. Kummerfeld, Kevin Leach, Michael A. Laurenzano, Lingjia Tang and
Jason Mars, "An Evaluation Dataset for Intent Classification and Out-of-Scope
Prediction", *Proceedings of the 2019 Conference on Empirical Methods in Natural
Language Processing and the 9th International Joint Conference on Natural
Language Processing (EMNLP-IJCNLP)*, 2019, DOI `10.18653/v1/D19-1131`,
<https://aclanthology.org/D19-1131/>. Title, full author list, venue, year and
DOI were read from that page in this session rather than recalled.

The figures below are that paper's Table 2, in-scope accuracy, **Full** data
condition, read from the ar5iv rendering of the arXiv preprint at
<https://ar5iv.labs.arxiv.org/html/1909.02027>. Its caption reads "Benchmark
classifier results under each data condition using the *oos-train* (top half)
and *oos-threshold* (bottom half) prediction methods." The Full condition is 100
in-scope training queries per intent, which is the split this project uses;
that was confirmed independently from the `clinc/oos-eval` README, which
describes `data_full.json` as 100 training, 20 validation and 30 test queries
per in-scope intent plus 100 out-of-scope training and validation queries and
1,000 out-of-scope test queries.

| Classifier | In-scope accuracy, oos-train | In-scope accuracy, oos-threshold |
| --- | --- | --- |
| FastText | 89.0 | 88.6 |
| SVM | 91.0 | 88.2 |
| CNN | 91.2 | 90.9 |
| Rasa | 91.5 | 90.9 |
| DialogFlow | 91.7 | 90.8 |
| MLP | 93.5 | 93.4 |
| BERT | 96.9 | 96.2 |

**Verification status, stated plainly.** The citation metadata is **verified**
against the ACL Anthology entry. The Table 2 figures rest on **one** fetched
source, the ar5iv rendering, fetched twice with different prompts and agreeing
both times. A second, independent check was attempted and **failed**: the ACL
Anthology PDF was downloaded but could not be text-extracted in this environment
(no PDF text-extraction tool available; a manual stream decompression recovered
only the references page). So this is one source read consistently, not two
independent readings of the typeset paper, and should be treated accordingly.

**Why this is context and not a result.** Each of the following alone would be
enough to void the comparison:

- **Different architectures.** The paper's classifiers include a fine-tuned
  BERT, a CNN over embeddings, an MLP, and two commercial platforms (DialogFlow,
  Rasa). This project's two predictors are a bag-of-words naive Bayes and a
  bag-of-words softmax regression, both deliberately tiny and CPU-only.
- **Different preprocessing and features.** The paper's systems bring their own
  tokenisation, embeddings and sub-word units. This project uses one fixed
  lower-cased ASCII word tokeniser with no stemming, no stop-word list, no
  n-grams and no sub-word units, held constant across both families by design.
- **Different evaluation protocol around out-of-scope queries.** Both of the
  paper's prediction methods involve out-of-scope data: *oos-train* adds
  out-of-scope examples as an extra training class, *oos-threshold* applies a
  confidence threshold. **This project excludes the `oos_*` portions entirely**,
  neither fitting on them nor scoring them, so its predictors were trained and
  evaluated in a setting the paper does not report a row for.
- **Different purpose.** The paper benchmarks classifiers. This project tests
  whether one runtime abstraction carries a semantic task, and chose its
  predictors for interface strain rather than for accuracy.

Read only as context: this project's small CPU predictors land in the region of
the paper's weaker reported benchmark classifiers and well below its strongest,
which is where a bag of words with no embeddings should be expected to land.
**No ranking, gap, or "points behind the state of the art" is claimed here,
because the protocols do not line up.**

#### 4. Overall Step 3 conclusion

The decision gate from `docs/next-steps.md` is: *can the same predictor/runtime
abstraction used for byte prediction (Steps 1, 2 and 2b) represent a useful
semantic prediction task without becoming an LLM wrapper?*

**Answer: yes, with the scope of that "yes" stated exactly.** The evidence
supporting it is abstraction-validity evidence only. The quality numbers above
play no part in it, and the fact that one family scored higher than the other is
irrelevant to this conclusion.

What was actually shown:

1. Two predictor families working on genuinely different principles - a
   generative, single-pass, closed-form, sparse-integer count table, and a
   discriminative, iteratively optimised, dense real-valued weight matrix with an
   L2 penalty, a convergence test and a numpy dependency - were both fitted
   behind the identical `fit(examples, labels)` /
   `predict(text) -> DecisionResult` shape.
2. Both reused `tinyai.decision.DecisionResult` unchanged, the same result type
   the byte-prediction work uses, rather than each getting its own.
3. Both reused `accuracy`, `macro_f1` and `confidence_summary` unchanged; no
   metric was reimplemented per family.
4. The benchmark driver needed **one import and one appended list entry**; its
   evaluation logic was not touched.
5. Neither predictor is an LLM wrapper. Both are stdlib or numpy code in this
   repository, with no network access (enforced by a repository hook), no
   pre-trained weights and no external API.
6. Sorting the strain into three tiers: the core contract held without
   qualification; the six metadata properties held, but two of them carry
   family-dependent meaning; training diagnostics have no home in the interface
   at all and had to be measured outside it, twice.

The hedges the evidence actually supports, and no fewer:

- **Two families is two.** This shows the interface is not merely a description
  of naive Bayes. It does **not** establish that the interface accommodates
  every future predictor, and it is not offered as such. A third, more
  structurally distant family - something sequence-aware rather than
  bag-of-words, or something that predicts incrementally from a partial input -
  could strain it in ways neither of these two did.
- **The two families share a feature representation on purpose.** Identical
  tokeniser, identical bag of word counts, identical train-only vocabulary. That
  was a deliberate control, so that quality differences would reflect the
  algorithm; it also means the interface was never asked to carry a different
  *representation*, only a different *algorithm*. `Representation`, Step 4's
  other proposed protocol, is therefore untested by Step 3.
- **The contract that held is wider than `fit`/`predict`**, and two of its six
  metadata fields are only well-defined per family, in prose.
- **One tier did strain, and not cosmetically**: the diagnostic that most
  qualified 3d's headline number - non-convergence, worth 1.60 accuracy points -
  had nowhere to live in the results file.
- **Out-of-scope detection was never in scope.** A large part of what CLINC150
  exists to measure is untouched, so "a useful semantic prediction task" here
  means 150-way in-scope intent classification and nothing more.

Stated once, separately, and claimed narrowly: on predictor *quality*, softmax
regression scored higher than naive Bayes on this one dataset under this one
tokenisation, by 0.0144 accuracy at the locked cap and 0.0304 at the diagnostic
cap, at 1,657 to 16,899 times the training cost, 5.4 times the model size and a
numpy dependency. That is a finding about two algorithms. It did not contribute
to the conclusion above, and it should not be quoted as if it had.

#### 5. Recommendation for what Step 4 should formalise

Step 4 in `docs/next-steps.md` is to "introduce `Predictor` and `Representation`
protocols only once two predictors exist", which Step 3 has now unblocked. What
follows is a recommendation about what to formalise, informed by what genuinely
strained rather than by speculation. It is not an implementation and proposes no
API surface.

1. **Formalise the tier-1 core first, exactly as it already is.** `fit` and
   `predict`, returning a result that carries a full normalised distribution
   over a declared label space. This needs no design work, only writing down.
   Two independent implementations already satisfy it unmodified, and that is
   the only part of Step 3 that is strong evidence.
2. **Formalise the tier-2 metadata separately, as explicitly optional
   introspection, and require each implementation to define its own ambiguous
   fields.** The evidence is that a resource-aware runtime wants to ask a fitted
   predictor how large it is and how many parameters it holds, and that both
   families could answer. The evidence is *also* that `stored_entries` and a
   dense-matrix size do not mean one thing across families. Keep them, require
   the implementation to document what it counts, and do not pretend a single
   number is comparable across families - the comparison table above needed a
   footnote for exactly this.
3. **Treat training diagnostics as an optional capability, and design it only
   once a third family exists.** This is the one genuine strain, and the honest
   response to a gap observed in one implementation is to gather more evidence
   before designing. What Step 3 *can* state concretely is the shape of the
   need, which is narrower than "expose the loss history": a caller needed to
   know **whether a fit finished for the reason the implementation considers
   success, or ran out of its budget**. That question is not specific to
   gradient descent - any anytime or budget-constrained predictor has it, and
   Step 2b's escalation work is full of budget-bounded computation - whereas
   `loss_history` is specific to iterative optimisation. A signal of the first
   kind would have carried 3d's caveat into the results file automatically. Do
   not design it from softmax regression alone.
4. **Do not formalise `Representation` from Step 3 evidence.** Step 3 held the
   representation fixed across both families by design and therefore produced no
   evidence about what a `Representation` protocol needs. Steps 1, 2 and 2b
   (bits, bytes, contexts) are the material for that, and Step 2b's existing
   "What this implies for the predictor interface" section is the input, not
   this one.
5. **Settle what `uncertainty` means before adding it**, as `docs/next-steps.md`
   already requires. Step 3 adds one relevant observation and no more: both
   families produce a top-1 confidence that separates correct from incorrect
   predictions (0.2959 and 0.4513), so a confidence signal is available from
   both - but the values sit on very different scales, and the convergence check
   showed the separation *falling* (0.4513 to 0.3843) as the same model was
   fitted better. Any definition should therefore be a stated formula over the
   returned distribution, not "whatever the predictor reports", and should not
   be assumed to improve as a predictor improves.

The cheapest next piece of evidence is a **third predictor family that is
structurally distant from a bag of words**, before or alongside the interface
extraction, because Step 4's quality depends entirely on how varied the
implementations behind it are. Note that Step 3f (Banking77) will not supply
this: it is a dataset replication and tests generalisation of the *result*, not
of the *interface*.

#### Caveats and limitations

- **Everything 3c and 3d caveated still applies and is not repeated in full
  here.** In particular: the `oos_*` portions are excluded entirely, so nothing
  measures out-of-scope detection; model sizes are in-memory rather than
  serialised, and 3c's is an approximate sparse figure while 3d's is an exact
  dense one; peak RSS is process-wide and is an upper bound, not an attribution;
  only one tokenisation was tried; the calibration signal shows separation, not
  calibration; 3d fixed four optimiser constants and tuned one, a weaker
  discipline than 3c's; 3d's L2 grid is coarse and its best value sat at the
  grid's own edge. See the 3c and 3d Caveats subsections above.
- **This compares exactly two predictor families on exactly one dataset.** A
  third, more different family - for example something sequence-aware rather
  than bag-of-words, or something predicting incrementally from a partial input
  - might strain the interface in ways neither of these did. The abstraction
  conclusion is explicitly not a claim about predictors in general.
- **The published-figures comparison is context, not a benchmark result.**
  Different architectures, different preprocessing and a different out-of-scope
  protocol, and the Table 2 figures rest on one fetched rendering of the
  preprint after an attempted independent extraction from the typeset PDF
  failed.
- **The convergence check raised an iteration cap after the fact.** It was
  raised on a training-objective diagnostic rather than on a test score, and the
  validation grid was not re-run, but it is still a knob turned after seeing
  3d's result. The locked figure for the 3d family remains the cap-300 one.
- **No converged figure for the softmax family exists at any cap tried**, so
  0.9056 is not "the converged number" either; it is a second, better-trained
  capped number. A higher cap would probably move it again, by less.
- **The convergence check varied one thing and left the selection alone**, which
  means the L2 grid was selected on validation at a 300-iteration cap and then
  used at a 3,000-iteration cap. Had the grid been re-run at the higher cap, a
  non-zero L2 might have been selected, since the iteration cap was itself
  acting as the implicit regulariser (3d's own observation). The diagnostic
  number therefore uses a tunable chosen under a different training budget, and
  is not a protocol-clean result for that reason as well.
- **Timings still have no error bars.** 3d recorded an 18.34 per cent spread in
  training time between two identical runs. Every training-time figure here, and
  every cost ratio computed from one, should be read as an order of magnitude
  rather than a precise cost.
- **Latency was not measured for the convergence-check refits.** That script
  times training and scores test once; it does not repeat the driver's cold,
  warm and batch protocol. Latency rows come from the benchmark run only.
- **Peak RSS in the convergence check cannot be attributed per configuration**,
  because both fits ran in one process and the measurement is a monotonic
  process-wide peak.

## Step 5: input normalisation before a token-billed model

### Question

Before text reaches a token-billed language model, which cheap CPU-only
transformations lower its token count, and what do they do to its meaning? The
decision: whether an input layer belongs in this project, and in which form.

### Novelty, stated plainly

None. The corrector is the textbook noisy-channel speller (edit-distance-1
candidates, count-based language model). What is new to the project is the kind
of predictor: `P(intended word | typed word, previous word)` is sequence-aware
and its label space changes on every call. Step 3e asked for a family that is
structurally distant from a bag of words.

### Setup

- **Data**: CLINC150, GitHub distribution, CC BY 3.0 Unported, SHA-256
  `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`, official
  splits, in-scope only. 4,500 test queries.
- **Typos**: synthetic. Each word of four or more letters receives one random
  delete, transpose, replace or insert with probability 0, 0.05, 0.10 or 0.20.
  Five typo seeds per non-zero rate; the tables show means.
- **Tokenisers**: `o200k_base` and `cl100k_base` (`gpt-tokenizer` 4.1.2) and
  `claude_legacy` (`@anthropic-ai/tokenizer` 0.0.4). The last is an old
  published tokeniser. Counts for current Claude models were **not measured**.
- **Hardware**: Intel Xeon 2.10 GHz, 2 cores, 8.4 GB RAM, Linux x86-64, Python
  3.13.18, numpy 2.5.5. This is not the Apple M3 used in Steps 1 to 3, so timings
  are not comparable with earlier steps.
- **Commit**: base `c185811`, Step 5 sources uncommitted at the time. Base seed
  20250921.

### Method

- `tinyai.normalise.NoisyChannelSpeller`, fitted on the 15,000 clean training
  queries. Gate: a word seen in training is never touched (the free coverage
  query recommended by Step 2b).
- `min_count` in {1, 2, 5, 10} and `context_weight` in {0, 0.5, 0.9, 0.99} were
  selected on validation by word error rate (WER) at a 0.10 typo rate. Selected:
  `min_count` 2, `context_weight` 0.9 (validation WER 0.0155).
- Meaning is checked with the locked Step 3c naive Bayes (alpha 0.05, clean
  training data). It is a proxy for intent only, and is **not** a language model.
- WER is the share of whitespace-separated words that differ from the original.

### Results

Spelling repair, `o200k_base` tokens over all 4,500 queries:

| typo rate | tokens, raw | tokens, repaired | change (%) | accuracy, raw | accuracy, repaired | WER, raw | WER, repaired |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 39,509 | 39,417 | -0.2 | 0.8751 | 0.8760 | 0.0000 | 0.0073 |
| 0.05 | 40,475 | 39,481 | -2.5 | 0.8612 | 0.8745 | 0.0248 | 0.0108 |
| 0.10 | 41,436 | 39,551 | -4.5 | 0.8479 | 0.8740 | 0.0495 | 0.0137 |
| 0.20 | 43,387 | 39,675 | -8.6 | 0.8148 | 0.8709 | 0.0994 | 0.0204 |

The other two tokenisers agree to within 0.6 percentage points.

Other transformations of the clean queries, `o200k_base`:

| transformation | tokens | change (%) | accuracy |
| --- | --- | --- | --- |
| none | 39,509 | 0.0 | 0.8751 |
| spelling, then surface grammar (capitals, apostrophes, final mark) | 43,636 | +10.4 | 0.8764 |
| spelling, then stop words dropped | 24,928 | -36.9 | 0.8580 |
| vowels dropped | 57,536 | +45.6 | 0.2369 |
| hex | 155,532 | +293.7 | n/a |
| base64 | 158,491 | +301.2 | n/a |
| deflate, then base64, per query | 180,038 | +355.7 | n/a |

All 4,500 queries joined into one document: 43,986 tokens plain and 43,618 as
deflate plus base64 (-0.8%). With `cl100k_base` the same change is +2.8%.

Fifty records with four fields, same content:

| format | `o200k_base` tokens | change (%) |
| --- | --- | --- |
| JSON, two-space indent | 2,078 | 0.0 |
| JSON, compact | 1,279 | -38.4 |
| TSV with a header row | 842 | -59.5 |

Compact JSON and TSV were both checked to round-trip exactly.

Cost of the corrector: 4,987 words and 30,585 stored counts, 0.08 s to fit, 85
and 109 us per query warm in two runs. Peak RSS for the whole driver was 67.5 MB.
Raw results: `results/normalisation_benchmark-20261223T012256Z.json`. A second
run reproduced every non-timing value identically.

### Discussion

**Observation.** Spelling repair saved 2.5 to 8.6 per cent of tokens on noisy
input and next to nothing on clean input. It recovered most of the accuracy the
typos had cost: at a 0.20 rate, 0.0561 of the 0.0603 lost.

**Observation.** Surface grammar polishing cost 10.4 per cent more tokens.
Capitals, apostrophes and punctuation are extra symbols.

**Observation.** Every opaque encoding of short text cost about four times the
tokens. Even one long document barely broke even.

**Interpretation.** A tokeniser is already a compressor fitted to ordinary text.
Removing redundancy a tokeniser exploits makes the text look like noise to it,
so character-level density and token-level density point in opposite directions.
Structural redundancy (indentation, repeated field names) is different: the
tokeniser has to spend tokens on it every time, so removing it pays.

**A failure the proxy hid.** On clean text the corrector changed 270 words.
Inspection showed some genuine repairs ("insurace" to "insurance") and many
false ones: "bees" to "been", "woman" to "roman", "auspicious" to "suspicious".
Accuracy still rose by 0.0009, because intent classification rarely depends on
the damaged word. Intent accuracy is therefore not enough evidence that meaning
is preserved, and this corrector is not safe to place in front of a model.

### Caveats

- Typos are synthetic and at most one per word. Real typing errors differ.
- The corrector knows only the 4,987 words of its training split.
- No language model was called. Answer quality and output tokens are unmeasured,
  so the stop-word result (-36.9%) shows cost, not that answers survive it.
- Fifty flat records favour TSV. Nested or sparse data would not.
- CLINC150 queries are lower-case and mostly unpunctuated, which exaggerates the
  relative cost of polishing.

### Conclusion and recommendation

An input layer is worth having, but mainly as **structural compaction**, not as
grammar correction or encoding. Lossless reformatting of structured payloads
saved 38 to 60 per cent here. Spelling repair is a quality feature with a small
token saving on noisy input. Do not pursue binary-to-text encodings.

Next: give the corrector a broad dictionary and a "keep" option and measure the
false-correction rate directly; then test the layer against a real local model.

### Relation to Rattle

Rattle is a verified systems language. Only an unofficial summary was read
(https://rattlelang.net/, a copy retrieved on 2026-12-22); its repository was
not inspected and nothing was built or run. According to that page, functions
carry `requires` and `ensures` contracts that the compiler must prove, and
array bounds become proof obligations rather than run-time checks.

- The overlap is in **verification**, not in bytes. This project's bytes are the
  data being predicted. Rattle's are those of the compiled executable.
- Step 5 supplies a concrete candidate property: `decode(encode(x)) == x` for a
  lossless compactor. The benchmark tests it on 50 records; a proof would cover
  every input. The existing bit and byte round trips have the same shape.
- A proof cannot establish that a prediction is right. "bees" to "been" is
  well-typed and in bounds. Only measurement catches it.
- A port is **PENDING** and has no measured benefit yet.

## Steps 5b and 5c: a safe corrector and a lossless compactor

### Question

Step 5 found that the corrector damaged correct words and that intent accuracy
did not show it. Can the input layer save tokens **without** that damage (5b),
and can structured data be compacted losslessly for any input (5c)?

### Setup and method

Dataset, typo model, tokenisers, seed and hardware are those of Step 5. Base
commit `b3a4884`, sources uncommitted at run time.

- **5b.** `NoisyChannelSpeller` gained a `lexicon` (words that are never changed;
  here the most frequent English words of `wordfreq` 3.1.1, code Apache-2.0,
  data CC BY-SA 4.0) and `min_confidence`. The primary metric is the share of
  words changed on clean text, an upper bound on damage because CLINC150
  contains genuine typos. Rule, on validation only: lowest WER at a 0.10 typo
  rate among settings that change at most 0.10% of clean words. Selected:
  100,000 words, `min_confidence` 0 (clean change 0.088%, noisy WER 0.0150).
- **5c.** `tinyai.compact.encode` proposes compact JSON and a tab-separated
  table, decodes each, discards any that does not return the same value, and
  keeps the cheapest. Payloads are synthetic, seeded, with real query text.

The CLINC150 test queries had already been scored in Step 5, so this is their
second use. The Step 5 inspection of test errors motivated 5b, so its test
figures are not fully independent.

### Results: corrector (test, mean of five typo seeds)

| typo rate | WER raw | WER Step 5 | WER safe | accuracy raw | accuracy Step 5 | accuracy safe | `o200k_base` change, safe (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.0000 | 0.0073 | 0.0012 | 0.8751 | 0.8760 | 0.8753 | -0.1 |
| 0.05 | 0.0248 | 0.0108 | 0.0077 | 0.8612 | 0.8745 | 0.8725 | -2.3 |
| 0.10 | 0.0495 | 0.0137 | 0.0140 | 0.8479 | 0.8740 | 0.8709 | -4.2 |
| 0.20 | 0.0994 | 0.0204 | 0.0266 | 0.8148 | 0.8709 | 0.8662 | -8.1 |

On clean text the safe corrector made 38 distinct changes. Most are genuine
repairs ("insurace", "brocoli", "thusday"). Some are still wrong: "jerkey" to
"jersey", "caymans" to "cayman", "well's" to "wells".

### Results: compactor (50 records, `o200k_base` tokens)

| shape | indented JSON | compact JSON | table | chosen | change against indented (%) |
| --- | --- | --- | --- | --- | --- |
| flat, 5 fields | 2,300 | 1,402 | 819 | table | -64.4 |
| sparse, up to 17 fields | 3,155 | 1,971 | 1,120 | table | -64.5 |
| nested objects and lists | 5,578 | 2,910 | 2,541 | table | -54.4 |
| every record has different keys | 2,202 | 1,402 | 1,863 | JSON | -36.3 |

About 6,000 generated values, including control characters, lone surrogates and
strings that look like numbers, round-tripped exactly. Encoding 50 records took
2.5 to 3.8 ms, check included. Peak RSS 151 MB, mostly the word list.
Raw results: `results/safe_normalisation_benchmark-20261223T014232Z.json`. A
second run reproduced every non-timing value identically.

### Discussion

- The word list cut clean-text changes by a factor of six at a small cost in
  repairs. There is a real trade-off: many typos of common words are themselves
  words in a large list, so the full 319,938-word list repairs less.
- `min_confidence` did not help. At every list size it raised noisy WER for
  little or no gain in safety. A coverage query again beat a signal computed
  from the output distribution, as in Step 2b.
- The compactor's cost function counts characters, not tokens. It chose the
  cheaper form in every `o200k_base` case. With the older `claude_legacy`
  tokeniser it did not: for one or three small records the table was sometimes
  1 to 3 tokens dearer than compact JSON. A caller can pass a token counter.

### Caveats

- No language model was called. Whether a model reads the table form as reliably
  as JSON is **unknown**, and it is the question that decides whether 5c is
  useful. It could not be tested here: the hosts that serve local model weights
  were not reachable from the machine used.
- Payloads and typos are synthetic. Current Claude token counts are unmeasured.

### Rattle, from its repository

This corrects the Step 5 note, which relied on an unofficial summary. Read at
commit `3237c1496bb7566637d2bacf51c67d8c984d4e56` (2026-12-17): the root,
language, zlib and rounding READMEs and the official agent skill. Nothing was
built or run. All claims below are the repository's own.

- **Our round-trip property already exists there as a theorem.** Its zlib
  example has `round_trip` with `ensures { result ≡ Some data.now }`, following
  from the contracts of `compress` and `decompress`.
- **Its key design transfers without the language.** Match-finding heuristics
  need no specification, because they can emit output only through a checked
  interface: a poor heuristic gives a larger stream, never a wrong one. 5c uses
  that structure, with a run-time check in place of a proof.
- **Floating point is within reach.** The rounding example proves seventeen
  `f32` functions correctly rounded for every argument. Properties of
  probabilities are therefore not ruled out, although the skill notes that the
  default tactic does not know `f64`.
- **Status.** Research preview, not maintained, not security audited, with known
  holes. x86-64 Linux only.
- **Cost.** Use needs 16 GiB of memory; building the compiler takes four to six
  hours on 12 cores with 32 GiB. That is above this project's 12 GB limit, for
  development rather than for the resulting program.

### Conclusion and recommendation

Keep the compactor: it is lossless by construction and saved 36 to 64 per cent
against indented JSON. Keep the safe corrector as an optional quality feature.
Do not port to Rattle now. The run-time check already guarantees that no wrong
output is returned, for 2.5 to 3.8 ms per 50 records, so a proof would remove a
small cost at a large price. Next is 5d, model comprehension.

## Step 5d: does a local model read the compact forms as well as JSON?

### Question

The compactor of Step 5c saves tokens only if the model still understands the
result. Does a local model answer questions about the same records as well from
compact JSON or a tab-separated table as from indented JSON?

### Setup

- **Models**: Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct, official GGUF files,
  Q4_K_M, Apache-2.0. SHA-256 of the 1.5B file
  `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`; of the two
  7B files `dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db` and
  `539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a`.
- **Runtime**: llama-cpp-python 0.3.38, CPU only, 2 threads, on the Step 5
  machine. Greedy decoding, at most 24 output tokens. Seed 20250922.
- **Data**: ten payloads of 20 synthetic records, with CLINC150 test queries as
  message text. Two fields (`refund`, `agent`) are each present on about half
  of the records.

### Method

Each payload has 18 questions, asked in all three formats: six **lookup** (a
field of a given id), six **reverse** (the id of a given message) and six
**missing** (does this record have a value for a field; half yes, half no). That
is 180 questions per format and model. The system prompt explains that an empty
table cell means that the field is absent. Scoring is exact match after
normalisation. Formats are compared with an exact McNemar test on paired
answers. The questions, prompt and scoring were fixed before any full run. A
one-payload trial of the 1.5B model came first, and the 7B model was added
because that trial showed the smaller model near chance on "missing".

### Results

Correct answers. The p-values compare with indented JSON and are not adjusted
for the number of comparisons.

| model | question | indented JSON | compact JSON | table | p, compact | p, table |
| --- | --- | --- | --- | --- | --- | --- |
| 1.5B | lookup (60) | 53 | 54 | 46 | 1.00 | 0.12 |
| 1.5B | reverse (60) | 30 | 30 | 37 | 1.00 | 0.17 |
| 1.5B | missing (60) | 30 | 30 | 33 | 1.00 | 0.65 |
| 1.5B | **all (180)** | **113** | **114** | **116** | 1.00 | 0.78 |
| 7B | lookup (60) | 59 | 56 | 60 | 0.25 | 1.00 |
| 7B | reverse (60) | 51 | 54 | 56 | 0.45 | 0.23 |
| 7B | missing (60) | 47 | 48 | 36 | 1.00 | **0.013** |
| 7B | **all (180)** | **157** | **158** | **152** | 1.00 | 0.46 |

| | indented JSON | compact JSON | table |
| --- | --- | --- | --- |
| mean prompt tokens | 1,253 | 815 (-34.9%) | 566 (-54.8%) |
| mean time per question, 7B (s) | 4.43 | 3.43 | 2.80 |

Of the 30 "missing" questions whose answer was yes, the 7B model got 19 right
from indented JSON and 10 from the table. Of the 30 whose answer was no, it got
28 and 26. The 1.5B model answered yes to every such question in both JSON forms,
so its score of 30 there is chance.

Raw results: `results/comprehension_benchmark-20261223T021407Z.json` (1.5B) and
`results/comprehension_benchmark-20261223T031701Z.json` (7B).

### Discussion

**Observation.** Overall accuracy did not differ detectably between formats for
either model. For finding a stated value, the 7B model was at least as accurate
from the table (116 of 120) as from indented JSON (110 of 120), a difference
within chance (p = 0.15).

**Observation.** The 7B model was worse from the table at saying whether a field
was present, mostly by answering no for a value that was there.

**Interpretation.** JSON states an absence by leaving the name out and a presence
by writing it next to the value. In a table the reader has to line up a cell
with a distant header, across empty cells. That would explain the error, but the
experiment does not isolate it.

### Caveats

- Twelve comparisons by question type were made (two models, two formats, three
  types). With a Bonferroni correction over the three types for the 7B table, p
  is 0.038; over all twelve it is not below 0.05. The effect needs replication.
- "Not detectably different" is not "equal": 180 questions can miss a gap of
  several points.
- One model family, one quantisation, 20 records, flat data, one prompt. Larger
  hosted models were not tested.
- The 7B process was stopped by a restart and run again from the start. The
  second run was killed for lack of memory after its last answer, while hashing
  the model file; the saved answers were then reloaded to write the result
  file. Peak memory in that file is therefore not that of the full run.

### Conclusion and recommendation

Compact JSON is the safe default: about 35 per cent fewer tokens with no loss
seen in either model. The table saves more, about 55 per cent, and suits
questions about values that are present. Avoid it where the answer depends on
which fields are missing. Next: write an explicit marker such as `none` in empty
cells, measure its token cost, and repeat the "missing" questions on new
records.

## Step 5e: does naming the gaps fix the table?

### Question

Step 5d suggested that a 7B model is worse from a table at saying whether a
field is present. Does that hold on new records, and does writing "none" in the
empty cells fix it? The answer sets the default layout of `tinyai-compact`.

### Setup and method

Models, runtime and machine are those of Step 5d. New seed (20251223), ten new
payloads of 20 records. Each payload has 18 questions: twelve **missing** (six
yes, six no, no repeats), three **lookup** and three **reverse**. Four formats;
the system prompt explains how each table marks a gap. The hypotheses, tests and
decision rule were committed in `159c6be` before any model output was seen:

- **H1**, 7B, "missing" questions: the empty-cell table is worse than compact JSON.
- **H2**, 7B, "missing" questions: the "none" table is better than the empty-cell table.
- **Rule**: a table may be the default only if it is less than 5 points behind
  compact JSON on "missing".

### Results

| | indented JSON | compact JSON | table, empty | table, "none" |
| --- | --- | --- | --- | --- |
| 7B, missing (120) | 97 | 89 | 85 | 86 |
| 7B, missing, answer yes (60) | 37 | 33 | 28 | 26 |
| 7B, lookup and reverse (60) | 58 | 56 | 58 | 57 |
| 1.5B, missing (120) | 61 | 60 | 70 | 82 |
| 1.5B, missing, answer yes (60) | 60 | 60 | 47 | 41 |
| 1.5B, lookup and reverse (60) | 38 | 41 | 39 | 41 |
| mean prompt tokens | 1,217 | 781 | 551 | 591 |

**H1 is not supported** (89 against 85, exact McNemar p = 0.50). **H2 is not
supported** (85 against 86, p = 1.00).

Secondary, unadjusted, 7B on "missing" against indented JSON: compact JSON
p = 0.077, empty table p = 0.012, "none" table p = 0.027. For the 1.5B model the
"none" table beat the empty table (82 against 70, p = 0.023).

Raw results: `results/missing_benchmark-20261223T132227Z.json` (1.5B) and
`results/missing_benchmark-20261223T140203Z.json` (7B).

### Discussion

**Observation.** The part of the 5d result that compared the table with indented
JSON appeared again, smaller: 10 points here against 18 in 5d. The part that
compared it with compact JSON did not: 3 points against 20.

**Observation.** Writing "none" cost 7 per cent more tokens and did not help the
7B model. It moved the 1.5B model from answering yes almost always towards an
even split, which raised its score, but it then missed more values that were
present.

**Interpretation.** The table is probably not special. Every shorter form scored
below indented JSON on this kind of question with the 7B model, so the cost may
come from shortening in general. This experiment was not designed to test that.

### Caveats

- One model family, 20 flat records, one prompt, synthetic data.
- "Not supported" is not "no effect": 120 pairs can miss a gap of several points.
- The comparisons with indented JSON were secondary and are not adjusted.

### Conclusion

By the rule, a table may be the default: it is 3.3 points behind compact JSON.
Gaps stay empty, because "none" costs tokens without helping the larger model.
For questions about what is missing, leave the data as indented JSON.

## Step 6: `tinyai-compact`

A command and a function over `tinyai.compact`, the first part of the project
meant for use outside it. It adds to Step 5c:

- **Wrapped lists.** An object around one list of records, the usual shape of an
  API reply, becomes one line for the object and a table for the list.
- **Exact input.** Plain `json.loads` silently drops duplicate keys and rounds
  long decimals. The command refuses both instead of losing them.
- Every output is decoded and compared with the input before it is returned.

`o200k_base` tokens on synthetic payloads (`experiments/compact_payloads.py`,
seed 20251223):

| payload | indented JSON | compact JSON | table |
| --- | --- | --- | --- |
| Salesforce-style query reply, 25 records | 2,586 | 1,889 (-27%) | 1,557 (-40%) |
| issue list, 25 records | 1,176 | 618 (-47%) | 382 (-68%) |
| log lines, 40 records | 1,129 | 605 (-46%) | 371 (-67%) |
| one settings object | 61 | 31 (-49%) | 31 (-49%, stays JSON) |

The query reply gains least because each record repeats a nested `attributes`
object, which the table keeps as JSON in a cell. Not tested: real captured
payloads, wrapped tables read by a model, and large hosted models.

## Step 6b: nested fields as dotted columns

### Question

Step 6 left nested objects as JSON inside a table cell. Does giving each nested
field its own column, such as `owner.name`, save tokens, and can a model still
read it?

### Method

A dot in an unquoted column name means nesting; a key that really contains a dot
is quoted. Records without the nested field leave a gap. Round trips were tested
on generated values, and the reading test decodes every payload before use.

`experiments/nested_benchmark.py`: ten payloads of 20 synthetic records, each
with two nested objects that share field names, so that an answer from the wrong
object is visible. 180 questions per format: 120 nested, 30 flat, 30 on whether
an optional nested field is present. The hypotheses and the rule were committed in
`b3057dc` before any model run: dotted columns may be used automatically only if
the 7B model is less than 5 points behind both other compact forms on nested
questions.

### Results: size

`o200k_base` tokens (`experiments/compact_payloads.py`). TOON is version 4.4.0
of the public encoder, with the cheaper of two delimiters.

| payload | indented JSON | compact JSON | table, JSON cells | table, dotted | TOON |
| --- | --- | --- | --- | --- | --- |
| Salesforce-style query reply, 25 records | 2,586 | 1,889 | 1,557 | 1,386 (-46%) | 1,370 (-47%) |
| issue list, 25 records | 1,176 | 618 | 382 | 382 (-68%) | 801 (-32%) |
| log lines, 40 records | 1,129 | 605 | 371 | 371 (-67%) | 449 (-60%) |
| nested orders, 25 records | 1,965 | 1,015 | 821 | 449 (-77%) | 503 (-74%) |
| nested orders with gaps, 25 records | 1,782 | 920 | 718 | 421 (-76%) | 1,171 (-34%) |

### Results: reading

| | indented JSON | compact JSON | table, JSON cells | table, dotted |
| --- | --- | --- | --- | --- |
| 7B, nested (120) | 107 | 104 | 96 | 105 |
| 7B, flat (30) | 30 | 30 | 30 | 27 |
| 7B, presence (30) | 26 | 27 | 25 | 20 |
| 7B, presence, answer yes (11) | 7 | 8 | 6 | 1 |
| 1.5B, nested (120) | 72 | 78 | 57 | 51 |
| 1.5B, flat (30) | 25 | 26 | 22 | 11 |
| mean prompt tokens | 2,061 | 1,216 | 1,120 | 791 |

Primary, 7B, nested, exact McNemar: dotted against JSON cells p = 0.078, against
compact JSON p = 1.00. Neither difference is detected. **The rule is met.**

Secondary, unadjusted: on presence the 7B model did worse with dotted columns
than with compact JSON (p = 0.016). The 1.5B model did worse with them than with
compact JSON on nested questions (p = 0.0002) and flat ones (p = 0.0001).

Raw results: `results/nested_benchmark-20261223T185451Z.json` (1.5B) and
`results/nested_benchmark-20261223T200431Z.json` (7B).

### Discussion

**Observation.** Dotted columns are about level with TOON on records of one shape,
and far shorter when some records lack a nested object or field. TOON then falls
back to an indented list.

**Observation.** The 7B model found nested values as well as in JSON, but said
"no" for ten of eleven optional fields that were present. Step 5d saw the same
direction of error; Step 5e did not confirm it against compact JSON.

### Decision

The rule permits automatic use. It is still **off by default** (`--dotted`),
because of the presence result, which the rule did not cover. This departs from
the plan in the cautious direction and is recorded as such.

### Caveats

- Eleven questions with the answer yes are few, and that comparison was secondary.
- One model family, synthetic data, one prompt per format. TOON was compared on
  size only; no model was asked to read it here.
- Gaps in the payloads were set by the author at a quarter of records. The gain
  over TOON depends on how common gaps are in real data.

## Step 7: point at the answer, or write it out?

### Question

Can a model that marks where a value is replace a language model that writes the
value out? The question follows Landmark (see
`docs/related-work-context-cost.md`), which was not tested: it is a hosted
product. An open model of the same kind was used instead.

### Setup and method

Task: given a request and its kind, return the value of each field. Data: SNIPS
custom intents (CC0), seven kinds, 210 test requests with 553 marked values.

| system | what it returns | trained on these labels |
| --- | --- | --- |
| tagger (`tinyai.tagger`) | positions | yes, 13,710 requests |
| GLiNER2 base, 208M parameters | positions | no |
| Qwen2.5 1.5B and 7B, Q4_K_M | JSON text | no |

The zero-shot systems saw the same field names and descriptions. Options were
chosen on development requests from the training files. The options, the primary
comparison and the rule were committed in `679c04f` before any test request was
run. A value is right only if it equals the marked words, ignoring case.

"Checked" drops each value that does not appear in the request. It costs nothing
and was the pre-set way to score the language model in the primary comparison.

### Results

| system | F1 | precision | recall | values not in the text | median s per request | peak RSS |
| --- | --- | --- | --- | --- | --- | --- |
| tagger | 0.956 | 0.957 | 0.955 | 0 of 552 | 0.0003 | 85 MiB |
| GLiNER2 base | 0.701 | 0.704 | 0.698 | 0 of 548 | 0.24 | 2,433 MiB |
| Qwen2.5 7B | 0.723 | 0.666 | 0.790 | 84 of 656 | 18.0 | 6,085 MiB |
| Qwen2.5 7B, checked | 0.777 | 0.764 | 0.790 | 0 of 572 | 18.0 | 6,085 MiB |
| Qwen2.5 1.5B | 0.464 | 0.347 | 0.698 | 522 of 1,111 | 6.3 | 2,226 MiB |
| Qwen2.5 1.5B, checked | 0.676 | 0.655 | 0.698 | 0 of 589 | 6.3 | 2,226 MiB |

Two CPU cores, Intel Xeon 2.10 GHz. The tagger holds 166,568 weights and trained
in 46 s. The language models wrote 54 (7B) and 65 (1.5B) tokens per request; the
other two wrote none.

**Primary.** GLiNER2 minus the checked 7B model: -0.076 (95% interval -0.115 to
-0.036). **The rule is not met**: GLiNER2 is 76 times faster, which passes, but
7.6 points behind, and the limit was 5.

Secondary: against the unchecked 7B model the difference is -0.022 (-0.062 to
+0.019). The check itself is worth 5.4 points to the 7B model and 21.2 to the
1.5B model.

### Exploratory: how many labels does the tagger need?

`experiments/tagger_curve.py`, not planned beforehand. Mean F1 over five random
subsets, same test requests:

| labelled requests per kind | 5 | 10 | 20 | 50 | 100 | 200 | 500 | 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F1 | 0.329 | 0.454 | 0.607 | 0.728 | 0.816 | 0.881 | 0.919 | 0.938 |

It passes GLiNER2 at about 50 and the checked 7B model between 50 and 100.

### Discussion

**Observation.** With labels, a predictor with fewer than 200,000 weights beat a
7B language model on this task by 18 points, in about a third of a millisecond.

**Observation.** Without labels, the pointing model did not match the 7B model.

**Observation.** On development data GLiNER2 scored between 0.59 and 0.75
depending only on how the fields were presented, and returned nothing for one
vaguely named schema.

**Interpretation.** Part of the tagger's lead is knowledge of this dataset's
conventions: whether "osteria restaurant" is one value or two, for instance. No
zero-shot system can know that. The comparison shows what labels are worth here,
not that perceptrons understand more than language models.

### Caveats

- Test requests resemble the training requests. Other wording would be harder.
- The language models saw no examples. A few in the prompt might help them.
- "Not in the text" includes rewording, such as "tune" to "song", as well as
  plain inventions. The 1.5B model also echoed field descriptions as values.
- Short requests, one record each. Landmark is sold for long documents with many
  records, which this does not test.
- The 7B option was chosen on 35 development requests and reused for the 1.5B.
- The tagger is told the kind of request. In use, that has to be predicted first.

### Decision

Do not add GLiNER2 to the runtime. Keep `tinyai.tagger` as the reference
`extract` predictor where about 100 labelled examples per kind exist. Always
check a language model's extracted values against the source.

Raw results: `results/extract_benchmark-*-20261223T*.json` and
`results/tagger_curve-20261223T224958Z.json`.

## Step 7b: labelled examples in the prompt

### Question

Step 7 compared a trained tagger with language models that had seen no examples.
Does the 7B model catch up when its prompt holds a few?

### Method

`experiments/fewshot_benchmark.py`: the model, requests, fields and scoring of
Step 7, with 10 labelled requests of the same kind given as earlier turns of the
chat. Ten was chosen over 20 on 35 development requests (checked F1 0.876 against
0.855). The plan was committed in `6041e77` before the test run. The rule: the
model has caught up if it is less than 5 points behind the tagger trained on all
labels.

### Results

| system | labelled requests per kind | F1 | median s per request |
| --- | --- | --- | --- |
| tagger | all (13,710 in total) | 0.956 | 0.0003 |
| Qwen2.5 7B, checked | 10 | 0.895 | 9.7 |
| Qwen2.5 7B, checked (Step 7) | 0 | 0.777 | 18.0 |
| tagger | the same 10 | 0.453 | under 0.001 |

**Primary.** The model with examples minus the full tagger: -0.061 (95% interval
-0.092 to -0.031). **The rule is not met**, by about one point.

Secondary: ten examples were worth 11.8 points to the model (8.1 to 15.4). On the
same ten examples the model beat the tagger by 44.2 points (39.3 to 49.1).

### Discussion

**Observation.** Against the exploratory curve of Step 7, the tagger needs between
200 (0.881) and 500 (0.919) labelled requests per kind to pass the model with
ten. Step 7 reported 50 to 100, which holds only for a model without examples.
**The decision in Step 7 that about 100 are enough is replaced by this figure.**

**Observation.** Values that were not in the request fell from 84 to 6. Those six
are rewordings, such as "two Am" to "2 Am", or a head count, not inventions.

**Observation.** The model with examples was faster, because the examples taught
it to leave out absent fields: 21 tokens per reply against 54.

### Caveats

- The test requests were used once before, in Step 7. No choice was made on them.
- One set of ten examples. Another set could move the score.
- Examples were available for every kind of request, and the kind was given.

### Conclusion

With few labels, put them in the prompt of a language model. With several hundred
per kind, train the tagger: it is better here and about 30,000 times faster.

## Step 7c: two small predictors doing one job

### Question

Every result so far is about one predictor. Can two be joined into something that
does a whole job, and what does joining them cost?

### Setup and method

`tinyai.reader` picks the kind of request with naive Bayes over words and pairs of
neighbouring words, then marks the fields with the tagger for that kind. It
answers "none" when the classifier chooses the off-topic class or is less than
0.6 confident, or when the tagger finds nothing in a kind that nearly always has
a field.

Tested on the 487 SNIPS validation requests whose text was not used in Steps 7
and 7b, and on the 1,000 `oos_test` requests of CLINC150, about subjects in no
training data. Options were chosen on 700 other real requests and 200 other
off-topic ones. Word pairs, the confidence limit and the agreement check were
added while looking at that practice data. Everything was then fixed in
`6028073`.

### Results

| part of the rule | limit | result | met |
| --- | --- | --- | --- |
| field F1 lost to a wrong or refused kind | less than 2 points | 1.1 (0.941 to 0.929) | yes |
| off-topic requests refused | at least 90% | 94.8% (95% interval 93.2 to 96.0) | yes |
| real requests refused | at most 2% | 2.7% (13 of 487; 1.6 to 4.5) | **no** |

**The rule is not met**, because of its third part. On practice data that figure
was 1.6 per cent, so the options were set too close to the limit.

The kind was right for 469 of 487 requests (96.3 per cent), and the kind and
every field for 408 (83.8 per cent).

| use on two cores of an Intel Xeon 2.10 GHz | |
| --- | --- |
| median time per request | 0.35 ms (slowest 1 per cent: above 1.6 ms) |
| start, including loading the model | 0.2 s |
| peak RSS | 80 MiB |
| saved model | 6.1 MB (1.2 MB compressed) |
| training | 62 s, 13,702 labelled and 13,800 off-topic requests |

The `use` block of the raw file gives 268 MiB for RSS. That is an artefact: the
child process inherited the high-water mark of its parent. 80 MiB was measured
from a shell, twice.

**Against a language model** (secondary). Qwen2.5 7B did the whole job in one
prompt with ten examples per kind, on 70 of the real requests and 30 off-topic:

| | reader | Qwen2.5 7B, checked |
| --- | --- | --- |
| field F1 | 0.928 | 0.758 |
| kind right (70) | 65 | 68 |
| real requests refused (70) | 3 | 0 |
| off-topic refused (30) | 28 | 26 |
| median time per request | 0.4 ms | 10.4 s |

F1 difference +0.169 (95% interval 0.095 to 0.250).

**Against one tagger for all kinds** (secondary). A single tagger with no
classifier reached F1 0.939, slightly above the reader's 0.929.

### Discussion

**Observation.** Joining the two cost 1.1 points of F1.

**Observation.** On practice data, asking the tagger to confirm the classifier
raised refusals of off-topic requests at a similar cost in real ones. Two weak
predictors checking each other did better than the first one alone.

**Observation.** The classifier did not improve the fields: one tagger for
everything did as well. What it adds is the name of the kind and the ability to
refuse.

**Observation.** Most refused real requests look like ordinary conversation, such
as "Can you find me, Hey Man?". Some accepted off-topic ones were about films,
such as "what movies are available", which a cinema tool might want.

### Caveats

- SNIPS requests resemble its training requests. People would phrase things in
  ways it has not seen.
- Real and off-topic requests come from two datasets, so part of the separation
  may be style rather than subject.
- The 7B model used one untuned prompt with field names and no descriptions. In
  Step 7b, told the kind and given descriptions, it reached 0.895 on other
  requests. A better prompt would probably narrow the gap.
- The reader needed thousands of labelled requests; the 7B model had 80 examples.

### Conclusion

The composition works well enough to use where a wrong refusal is cheap, for
example when a refused request goes to a person or a larger model. It is not yet
good enough to refuse on its own. The next test should be that hand-over: small
predictors first, a large model only when they decline.

## Step 7e: handing the hard ones to a large model

### Question

Does it help to let the small reader answer what it is sure of and pass the rest
to a large model?

### Setup and method

The reader of Step 7c passes a request to Qwen2.5 7B when it refuses it, or when
its tagger is unsure. Unsure means a small max-marginal margin
(`SpanTagger.margin`): how far the best marking is ahead of the best different
one. On 689 practice requests, the 20 per cent with the smallest margin held 57
of the 85 wrong readings, so the signal finds mistakes.

The 7B model used the prompts of Steps 7b and 7c, ten examples per kind, and
values not in the text were dropped. Requests: the 487 real ones of Step 7c and
100 of its off-topic ones. Cut-offs and rule were fixed in `15c4ad2`.

### Results

| handed over | real requests handed over | F1 | real refused | off-topic refused (100) | mean s per real request |
| --- | --- | --- | --- | --- | --- |
| nothing (reader alone) | 0 | 0.929 | 13 | 93 | 0.0004 |
| refused | 13 | 0.934 | 1 | 85 | 1.1 |
| refused and least sure 5% | 36 | 0.935 | 1 | 85 | 1.4 |
| refused and least sure 10% | 59 | 0.925 | 1 | 85 | 1.8 |
| refused and least sure 20% | 104 | 0.916 | 1 | 85 | 2.6 |

| part of the rule, at 20% | limit | result | met |
| --- | --- | --- | --- |
| gain in F1 | at least 1 point | -1.4 (95% interval -2.8 to 0.0) | **no** |
| real requests refused | at most 2% | 0.2% (1 of 487) | yes |
| off-topic requests refused | at least 90% | 85% | **no** |
| real requests handed over | at most 25% | 21% | yes |

**The rule is not met.**

On the 91 requests the reader answered but was unsure of:

| | reader right | reader wrong |
| --- | --- | --- |
| 7B right | 26 | 15 |
| 7B wrong | 28 | 22 |

### Discussion

**Observation.** The reader knew where it was weak: it got 54 of those 91 fully
right (59 per cent), against 84 per cent of all real requests. The 7B model got
41 (45 per cent). The requests that are hard for the small model were hard for
the large one too.

**Observation.** Handing over only the refused requests did help real ones: 12 of
13 were given a kind again, 10 of them the right one, for +0.4 points of F1 (0.1 to 0.9). It also let in 8
off-topic requests that the reader had rightly refused, such as "watch the fbi".

**Interpretation.** Being unsure is a reason to ask someone better at the task,
not someone larger. Some of the gap is convention rather than understanding: the
labels want "in six months" where the 7B model wrote "six months".

### Caveats

- The large model was 7B, quantised, with ten examples and no tuning. A stronger
  model could turn this result round. That was not tested.
- These requests were already used in Step 7c. No choice was made on them.
- Mean times assume one request at a time on two CPU cores.

### Conclusion

Do not hand over by uncertainty alone. First check that the second model does
better on exactly the requests that would be passed to it. For this reader, pass
on refusals only, and only where letting in some off-topic requests is cheap.

## Step 7d: receipts with several items

### Question

Steps 7 to 7e used short requests with one record each. Landmark, the product that
prompted Step 7, is sold for documents with many records. Does pointing still
work when each value must stay with its own record?

### Setup and method

CORD v2 (CC BY 4.0; Park and others, 2019): Indonesian shop receipts. Each item
bought is a record with a name, a count and a line price; a receipt has 1 to 22.
The text is the labelled OCR words, line by line. Scoring pairs found items with
real ones (Hungarian method) and counts a field only inside its own item.

| system | how it works | trained on CORD |
| --- | --- | --- |
| tagger (`tinyai.tagger`) | marks spans; the first span of each item has its own label, so it learns where items start | 800 receipts |
| GLiNER2 base | marks spans as a list of "item" structures | no |
| Qwen2.5 7B, Q4_K_M | writes JSON, with 3 example receipts in the prompt | no |

Values not in the text were dropped for every system. Options were chosen on
validation receipts. The plan was committed in `bdfa879` before any test receipt
was read. Rule: pointing holds up on documents with several records if the
tagger is at most 3 points behind the 7B model.

Line building was chosen on training and validation labels: CORD's row numbers
lost fewer items than splitting rows by word height (5 receipts against 11). The
test labels of both were also seen. Either way every system reads the same text.

BIO tagging of CORD receipts is not new: the dataset's authors published it in
2019 (Hwang and others, "Post-OCR parsing: building simple and robust parser via
BIO tagging"). What is measured here is the comparison.

### Results

100 test receipts, 251 items, 717 fields. Two cores of an Intel Xeon 2.10 GHz.

| system | F1 | F1 ignoring which item | receipts fully right | median s per receipt | peak RSS |
| --- | --- | --- | --- | --- | --- |
| tagger | 0.912 | 0.922 | 67 | 0.0011 | 170 MiB |
| Qwen2.5 7B | 0.839 | 0.840 | 50 | 35 | 6,121 MiB |
| GLiNER2 base | 0.678 | 0.685 | 24 | 0.30 | 2,500 MiB |

**Primary.** Tagger minus 7B: +0.074 (95% interval +0.037 to +0.116). **The rule
is met**: the tagger is ahead, not behind.

The 7B model took 74 minutes for the 100 receipts and wrote 7,483 tokens, about
30 per item. The longest receipt took 165 s. The tagger holds 67,971 weights.

By receipt size (F1, tagger against 7B): one item 0.910 against 0.738 (39
receipts); two or three items 0.927 against 0.838 (44); four or more 0.898
against 0.881 (17).

### Exploratory: what the 7B model got wrong

Not planned. Of its 36 wrong counts, 27 were tidied: "x1", "1X" or "1 x" written
as "1". It also added a count of "1" to 23 items that show none, and listed
toppings that CORD counts as part of an item. Compared by their digits only,
counts change the result:

| | F1, counts exact | F1, counts by digits |
| --- | --- | --- |
| tagger | 0.912 | 0.914 |
| Qwen2.5 7B | 0.839 | 0.884 |
| difference | +0.074 (+0.037 to +0.116) | +0.030 (-0.002 to +0.067) |

### Discussion

**Observation.** Grouping cost almost nothing. F1 rose by 1.0 point for the tagger
and 0.1 for the 7B model when fields were scored without regard to their item.
Neither system mixed up which price went with which dish.

**Observation.** Most of the 7B model's deficit was the convention of copying the
count exactly. Read for meaning, the two were close.

**Observation.** The 7B model did relatively worse on short receipts, mostly by
listing toppings as items, and nearly matched the tagger on long ones.

**Interpretation.** On this task the cost of writing out values was paid in time
and memory rather than accuracy: about 30,000 times slower and 36 times more
memory for a similar reading.

### Caveats

- Only labelled words are in the text, so shop names, addresses and dates are
  missing. Real receipts would be noisier.
- The receipts are Indonesian, short (median 20 words) and from one dataset.
- The tagger saw 800 labelled receipts; the 7B model saw 3.
- One prompt for the 7B model. Telling it to copy counts as written might close
  part of the gap; that was not tested.
- The count-by-digits comparison was chosen after the results were seen.

### Correction, 2026-12-28

Found when the saved answers were scored again for the technical report.

- **Items per receipt.** The 100 test receipts have 1 to 11 items, not 1 to 22 as
  the setup says. The longest has 22 lines of text.
- **Counts by digits.** The +0.030 (-0.002 to +0.067) in the table above could not be
  reproduced exactly. With everything but digits removed from the counts, the tagger
  scores 0.9135 and the 7B model 0.8824: +0.031 (-0.001 to +0.068).

The planned comparison (+0.074, +0.037 to +0.116) was reproduced exactly, so the
conclusion stands.

### Conclusion

Pointing held up on documents with several records, and grouping was not the hard
part. With labels, a 68,000-weight tagger matched or beat a 7B model at a tiny
fraction of the cost. Without them, the 7B model is the better choice here; the
open pointing model, GLiNER2, was well behind both.

## Step 7f: a stricter prompt for the receipts

### Question

In Step 7d most of the 7B model's deficit came from tidying counts ("x1" written
as "1"), adding counts that are not shown, and listing toppings as items. Does
telling it not to do these things bring it within 3 points of the tagger?

### Method

The model, examples, receipts and scoring of Step 7d. The prompt adds three
instructions: copy counts character for character, leave out a count that is not
shown, and do not list toppings or extras as items. On 30 validation receipts it
scored the same as the old prompt (0.851; 6 receipts changed, 3 for the better).
The question and threshold were committed in `521ce9a` before the test run.

The prompt was written after seeing the old prompt's errors on these same test
receipts. That favours the model.

### Results

| | F1 (checked) | receipts fully right | items listed (251 real) | median s per receipt |
| --- | --- | --- | --- | --- |
| tagger (Step 7d) | 0.912 | 67 | 246 | 0.0011 |
| Qwen2.5 7B, stricter prompt | 0.842 | 53 | 266 | 23 |
| Qwen2.5 7B, Step 7d prompt | 0.839 | 50 | 255 | 35 |

**Primary.** Tagger minus the stricter 7B: +0.070 (95% interval +0.035 to
+0.110). **The model did not come within 3 points.**

Secondary: stricter minus old prompt +0.004 (-0.019 to +0.029).

| errors of the 7B model | old prompt | stricter prompt |
| --- | --- | --- |
| counts wrong | 36 | 21 |
| of which the same digits, tidied | 32 | 12 |
| counts added where none is shown | 23 | 24 |
| items listed beyond the real ones | 4 | 15 |

### Discussion

**Observation.** The instruction on counts was mostly followed: tidied counts fell
from 32 to 12. The other two were not: the model still added counts, and it listed
more toppings as items, not fewer.

**Observation.** The gains and losses nearly cancelled, so the gap stayed about 7
points, even with a prompt aimed at these exact receipts.

**Interpretation.** The tagger learned the dataset's conventions from 800 examples.
Telling the model about them in words fixed one and not the others.

### Caveats

- One rewording, three examples, one model. Other wordings or more examples might
  do better.
- These test receipts were used before, and the prompt was written from their
  errors.

### Conclusion

The conclusion of Step 7d stands: on these receipts the tagger is about 7 points
ahead, and a prompt aimed at the 7B model's errors did not change that.

## Step 8: one network, three ways of writing the text

### Question

Step 1 found that counting extracts much less from bits than from bytes, and
noted that a model which shares what it learns between contexts might use bits
differently. Proposed by the user on 2026-12-23: would a small trained network
do better on bits, or on base64, than on bytes?

### Method

One network, trained the same way on the same text written three ways: bytes
(256 symbols), base64 (64 symbols, 4 per 3 bytes) and bits (2 symbols, most
significant bit first, 8 per byte). The plan, network and threshold were
committed in `cf074cd` before any test score was seen
(`experiments/neural_representation_benchmark.py`).

- **Data:** enwik8, the frozen Step 1 slices cut to whole 3-byte groups:
  train 6,399,999 bytes, validation and test 799,998 bytes each. The cloud
  workspace could not reach the original host, so the corpus came from a
  public GitHub copy with the same SHA-256 (see `docs/datasets.md`).
- **Network:** the previous 24 bytes as context (24 bytes, 32 base64
  characters or 192 bits), embedded at 16 numbers per byte of context
  (16 per byte, 12 per base64 character, 2 per bit), two hidden layers of 512
  with GELU, softmax over the symbols. 595,200 parameters for byte, 493,376
  for base64 and 460,806 for bit; the difference is the embedding table and
  the output layer.
- **Training:** JAX 0.12.2 and Optax 0.2.9 on CPU. Adam, batch 256, one pass
  over every training position in a shuffled order, 1% warm-up then cosine
  decay. Every representation sees the same text once, so bit takes 199,999
  updates, base64 33,333 and byte 24,999.
- **Learning rate:** from 0.0003, 0.001 and 0.003 by validation bits per byte
  after an eighth of the training (seed 0): 0.003 for byte and base64, 0.001
  for bit. Then seeds 1, 2 and 3 on the whole training slice.
- **Scoring:** test loss in bits, summed per 3-byte group so all three are
  scored on the same 799,974 bytes; the first 24 bytes are not scored.
  Intervals from 10,000 paired resamples of 1,000-group (3,000-byte) blocks.
- **Hardware:** Intel Xeon at 2.80 GHz, 2 cores, 7.8 GiB RAM, Linux x86_64,
  Python 3.13.18, numpy 2.5.3. Raw results: `results/neural_repr/` (gitignored).

### Results

| representation | test bits per byte, seeds 1 / 2 / 3 | mean of seeds | parameters | updates | train s per run | test scoring s |
| --- | --- | --- | --- | --- | --- | --- |
| byte | 2.2259 / 2.2241 / 2.2265 | **2.2255** | 595,200 | 24,999 | 201 to 203 | 6.1 |
| bit | 2.5926 / 2.5726 / 2.5681 | 2.5778 | 460,806 | 199,999 | 1,368 to 2,095 | 47 to 72 |
| base64 | 2.6421 / 2.6406 / 2.6386 | 2.6404 | 493,376 | 33,333 | 232 to 239 | 6.9 to 7.9 |

**Primary.** Against byte, with the three seeds averaged:

| | difference, bits per byte | 95% interval | rule (upper end below +0.05) |
| --- | --- | --- | --- |
| bit minus byte | +0.352 | +0.343 to +0.362 | not met |
| base64 minus byte | +0.415 | +0.402 to +0.429 | not met |

**The rule is not met for either.** Bytes stay the unit for this kind of
model.

The predictions were half right: byte was best and bit more than 0.3 behind,
but base64 was not within 0.3 of byte, and it came last, behind bit.

Secondary, against Step 1's best counting models on the same test slice
(Step 1 used the uncut slice of 800,000 bytes):

| | counting (Step 1) | network (mean of seeds) | change |
| --- | --- | --- | --- |
| byte | 2.5282 (order 4) | 2.2255 | -0.303 |
| bit | 3.3397 (with position, order 16) | 2.5778 | -0.762 |

Secondary, the position of the symbol in its byte or 4-character group given
as an extra input (seed 1 only, chosen learning rate): bit 2.5698 against
2.5926 without it (-0.023); base64 2.6175 against 2.6421 (-0.025). Both still
more than 0.34 behind byte.

Cost per run. Peak memory 385 to 486 MiB for byte, 558 to 562 MiB for base64
and 1,278 to 1,329 MiB for bit (whole process, high-water mark). A single
prediction took about 0.30 to 0.55 ms warm through JAX, dominated by call
overhead rather than arithmetic, so per byte about 0.3 ms for byte, 0.4 ms for
base64 and 2.5 to 4.4 ms for bit. The first call took 0.13 to 0.18 s
(compilation). Bit timings varied by half between seeds on the same machine,
so the bit times are shared-machine noise as much as cost.

### Discussion

**Observation.** The network helped bits much more than bytes (0.76 against
0.30 bits per byte), as Step 1's caveat expected: a lookup table cannot share
anything between bit contexts, a network can.

**Observation.** It was not enough. With the same text, the same context and a
similar number of parameters, bits ended 0.35 bits per byte behind bytes, even
with eight times as many updates. Telling the network where it was inside the
byte closed only 0.02 of that.

**Observation.** Base64 did worst, though each base64 symbol carries more of a
byte than a bit does. A base64 character mixes the end of one byte with the
start of the next, so the network has to learn which bits of which byte it is
guessing, in four rotating patterns. Being told the position closed only 0.02.

**Interpretation.** On this text the byte is a natural unit: letters and
markup are bytes, and a byte model predicts a whole letter in one step from a
table of 256. Splitting it, cleanly (bits) or across boundaries (base64), makes
the same network do more work per byte for a worse score. The byte network
also beat every counting model in Step 1 and the lzma reference (2.4406).

### Caveats

- One kind of network (a fixed window and two dense layers), one pass over 6.4
  MB, one corpus of Wikipedia markup. A sequence model, longer training or more
  text could narrow the gaps; nothing here shows they would close.
- The chosen learning rate for byte and base64 was the largest tried, so a
  larger one might help those two. It is unlikely to change the order, since
  it would help byte as well.
- Equal text, not equal compute: bit got eight times the updates and cost
  about eight times the time. At equal compute it would be further behind.
- The position variants are one seed each; seed spread for bit was 0.025, so
  their gain of 0.023 is within noise.
- Timings come from a shared two-core cloud machine and varied between runs.

### Conclusion

No. A small trained network does far better on bits than counting did, but on
the same text it still predicts bytes best, by 0.35 bits per byte over bits and
0.41 over base64. Bytes stay the unit for the project's small predictors, and
step 8b (a bigger model for bits or base64) is not justified by these numbers.

## Step 9: the byte network on a neural processing unit

### Question

Proposed by the user on 2026-12-28. The project targets the CPU. Do its small
models gain enough from an NPU (here the Apple Neural Engine, reached through
Core ML) to justify a separate code path in a future runtime?

### Method

Fixed in `experiments/npu_benchmark.py` before any run on the Mac (plan merged
in #7; two fixes before the measured run: a Python version that coremltools
supports, and the macOS 14 operation set for the lookup layer).

- **Models:** the Step 8 byte network retrained in the cloud with seed 1 (test
  2.22586 bits per byte, as in Step 8; numpy on the Mac gives the same), and the
  same shape with hidden layers of 2,048 (`wide2k`) and 8,192 (`wide8k`),
  random weights, for timing only.
- **Settings:** numpy on the CPU (float32), and Core ML with compute units
  CPU_ONLY, CPU_AND_GPU, CPU_AND_NE and ALL, at float16 and float32, with
  batches of 1, 64 and 4,096 windows. Where Core ML planned each operation is
  read from its compute plan.
- **Measures:** median and 95th percentile latency, bytes per second (one
  window per byte), CPU, GPU and Neural Engine power from `powermetrics` over
  about 10 s, minus a reading at rest, and test bits per byte at batch 4,096.
- **Machine:** Apple M3, macOS 27.3.1, Python 3.13.9, numpy 2.5.5,
  coremltools 9.0, commit `6cc07c0` (the run file records `e0bbf3d`, the same commit before the authorship rewrite). Laptop in normal use, one run. Raw
  results: `results/npu/npu_benchmark-20261228T124553Z.json` (gitignored).

### Results

Trained network, best setting of each kind (bytes per second):

| batch | best CPU setting | best setting with Neural Engine work | ratio |
| --- | --- | --- | --- |
| 1 | Core ML CPU, float16: 14,545 | none: Core ML planned every operation on the CPU | n/a |
| 64 | Core ML CPU, float16: 771,084 | ALL, float16: 161,006 | 0.21 |
| 4,096 | Core ML CPU, float16: 1,706,578 | ALL, float16: 1,037,444 | 0.61 |

For comparison, numpy managed 12,170, 123,871 and 70,619 bytes per second at
the three batch sizes. With the Neural Engine, Core ML placed 8 of the 15
operations there and kept the lookup, reshapes and casts on the CPU.

Test bits per byte at batch 4,096: float32 on any unit 2.22586; float16 on the
CPU 2.22879 (+0.0029); float16 with the Neural Engine 2.22908 (+0.0032).

**Primary.** Speed: the Neural Engine was never faster than the best CPU
setting for the trained network, let alone twice as fast. Energy: computed as
planned (power minus the reading at rest, per byte), the best Neural Engine
setting at batch 4,096 used 90 nJ per byte against 742 for the CPU, which
meets the letter of the rule. That reading is not trustworthy: 23 of the 81
settings drew less power than the reading at rest, so the rest reading was off
by more than the differences being measured (this setting was 56 mW above it).
**The speed part of the rule is not met; the energy part is inconclusive.**
No NPU path is added.

Predictions: one window at a time, the Neural Engine was no faster than the
CPU (correct; Core ML did not use it at all); at 4,096 it would be faster
(wrong, it was slower); float16 changes the score by less than 0.01 (correct).

Exploratory, not planned: total power per byte without subtracting the rest
reading, which avoids that error but includes the idle machine, was 4,455 nJ
with the Neural Engine against 5,813 on the CPU at batch 4,096 (0.77).

Wider networks (speed, best Neural Engine setting against best CPU setting):

| model | batch 64 | batch 4,096 |
| --- | --- | --- |
| wide2k | 2.19 | 3.86 |
| wide8k | 1.13 | 0.92 |

### Discussion

**Observation.** For the project's own network, Core ML on the CPU at float16
was the fastest setting at every batch size, about 24 times numpy at batch
4,096. The Neural Engine only paid off for the 2,048-wide network, about 9
times larger (5.5 million parameters against 0.6 million), and stopped
paying off again at 8,192 (72 million, about 120 times larger).

**Interpretation.** At this size the work is too small to cover the cost of
moving data to the Neural Engine and back, and the operations it cannot run
stay on the CPU. Most of the gain available on this Mac comes from a better
CPU path (Core ML's float16 kernels), not from the NPU.

### Caveats

- One Mac, one run, a laptop in use; timings vary (the 95th percentile is up
  to four times the median for some settings).
- The power method could not measure differences of a few hundred milliwatts.
  A fair energy test needs repeated rest readings between settings, or energy
  over a long fixed job.
- Only Apple's NPU, through Core ML. Other NPUs and runtimes were not tested.

### Conclusion

No. For networks of the size this project uses, the Neural Engine was slower
than the CPU, and the energy reading could not show a real saving. CPU stays the
target, and NPUs stay out of scope unless the models grow about tenfold.

## Step 10: which "how sure am I?" signal predicts mistakes

### Question

A predictor can say how sure it is in several ways. Which one best picks out
the answers that turn out wrong? The answer fixes what `uncertainty` means in a
future `Prediction` type (`docs/concepts.md`), and Step 7e showed that the
choice matters: handing over the "unsure" requests made results worse.

### Method

Fixed in `experiments/uncertainty_benchmark.py` (`2dff123`) before any score
was computed. Signals: `top` (1 minus the probability of the chosen answer),
`entropy`, `margin` (second probability minus first), the tagger's smallest
max-marginal margin (`tagger`, reader only) and the mean of the ranks of `top`
and `tagger` (`joint`). Predictors: the Step 7c reader on its 487 real test
requests and the 100 off-topic ones of Step 7e (wrong: not read fully right,
or an off-topic request not refused); the Step 8 byte network (seed 1) on the
799,974 scored test bytes (wrong: its top guess is not the next byte). Measure:
AUROC for telling wrong from right (0.5 is chance), with 95% intervals from
10,000 paired resamples of requests or 1,000 of 3,000-byte blocks. Cloud
machine, two cores; raw results
`results/uncertainty_benchmark-20261228T142147Z.json` (gitignored).

### Results

| signal | reader (86 of 587 wrong) | byte network (350,187 of 799,974 wrong) |
| --- | --- | --- |
| top | 0.621 | **0.864** |
| entropy | 0.617 | 0.854 |
| margin | 0.621 | 0.855 |
| tagger | **0.682** | n/a |
| joint | 0.687 | n/a |

Differences: reader entropy minus top -0.004 (95% -0.014 to +0.006), margin
minus top +0.000 (-0.003 to +0.004); network entropy minus top -0.010 (-0.010
to -0.009), margin minus top -0.009 (-0.010 to -0.009); reader joint minus
tagger +0.005 (-0.044 to +0.055).

**D1.** Neither `entropy` nor `margin` beat `top`, for either predictor, so
**`uncertainty` is 1 minus the top probability.** **D2.** Joining the two
stages of the reader did not beat the tagger's signal alone by 0.02, so **a
composed predictor need not report a joined uncertainty.**

Predictions: `margin` within 0.01 of `top` for both (correct); `entropy` below
`top` for the network (correct); `tagger` the best single signal for the reader
(correct); `joint` at least 0.02 above it (wrong).

Secondary. The least sure 20% held 32 of the 86 wrong readings for every
single signal (the same count; `top`, `entropy` and `margin` come from one
distribution and mostly pick the same requests) and 29 for `joint`; for the
network, 38% of wrong guesses for `top`. Calibration of `top` (expected
calibration error, 15 bins): 0.007 for the network, 0.036 for the reader's
choice of kind.

### Discussion

**Observation.** On the byte network the plain top probability was both the
best signal and well calibrated. On the reader, all the signals from the kind
classifier were weak (about 0.62), and the tagger's margin was better.

**Interpretation.** The reader's mistakes are mostly in the details, which the
kind classifier cannot see, so its confidence says little about them. That fits
Step 7e: what is "unsure" depends on which stage made the mistake. The simplest
definition is enough for the type; a composed predictor should report the
uncertainty of the stage that decides the answer, not a mixture.

### Caveats

- Two predictors, one data set each. The reader's test requests have been used
  in earlier steps (nothing was chosen on them here).
- 86 wrong readings make the reader's intervals wide.
- AUROC measures ranking, not where to set a cut-off.

### Conclusion

`Prediction.uncertainty` should be 1 minus the top probability: as good as or
better than entropy and margin on both predictors, and already what
`min_confidence` uses. Joining signals across stages bought nothing measurable.

## Step 11: labels written by a large model

**Status: DONE on 2026-12-29. Negative result: the rule is not met.** The tagger
trained on the 7B model's labels is 7.5 points behind the one trained on human
labels; the limit was 5. The plan below was approved on 2026-12-28 and fixed by
the commit that adds `experiments/distillation_benchmark.py` (`b87d758`), before
any test request was scored. Only the machine changed afterwards, as noted under
"Cost and setup". Results follow the plan.

### Question

Step 7b ended with a rule of thumb: with few labels, put them in the prompt of
the 7B model; with several hundred per kind, train the tagger. Can the 7B model
remove that gap by labelling the requests itself? If ten human labels per kind
and a pile of unlabelled requests are enough, the large model is needed once,
to label, and never again at run time.

### Novelty, stated plainly

Mechanism, in plain words: a large model marks the fields in unlabelled
requests, and a small model is trained on its answers.

Established as:

- **Knowledge distillation**: Hinton, Vinyals and Dean, "Distilling the
  Knowledge in a Neural Network", 2015, https://arxiv.org/abs/1503.02531. That
  work trains on the teacher's probabilities. Training on the teacher's written
  output, as here, is closer to Kim and Rush, "Sequence-Level Knowledge
  Distillation", EMNLP 2016, https://aclanthology.org/D16-1139/.
- **Language models as annotators**: Zhang, Li, Ma, Zhou and Zou, "LLMaAA:
  Making Large Language Models as Active Annotators", Findings of EMNLP 2023,
  https://aclanthology.org/2023.findings-emnlp.872/. On entity and relation
  extraction, its abstract reports small models that outperform their teacher
  within hundreds of labelled examples.
- **The same for slot filling**: Rana, Hacioglu, Gopalan and Boothalingam,
  "Zero-shot Slot Filling in the Age of LLMs for Dialogue Systems", COLING 2025
  Industry Track, https://aclanthology.org/2025.coling-industry.59/.

A warning from the same literature: Lu and Smith, "Feeding LLM Annotations to
BERT Classifiers at Your Own Risk", 2025, https://arxiv.org/abs/2504.15432,
report lower and less stable scores than with gold labels in text
classification.

Also known as: pseudo-labelling, weak supervision, teacher and student. The
control below, in which the small model labels for itself, is self-training
(Yarowsky, ACL 1995, https://aclanthology.org/P95-1026/, is an early case).

What is NOT claimed as new: any of this. What is left is a measurement: whether
it works when the student is a perceptron with under 200,000 weights, on a CPU,
and what the labels cost.

Checked on 2026-12-28 from the arXiv and ACL Anthology entries (titles, authors,
abstracts where given). Not verified: the full papers were not read, and no
search was made for a perceptron or CRF student.

### Method

Two parts. Only part A is planned in full.

- **A. Label.** The 7B model marks the fields in real SNIPS requests whose human
  labels are hidden from it. Both taggers see the same requests, so a difference
  in score comes from the labels alone.
- **B. Write.** The model invents the requests as well. This adds a second
  cause, wording that is unlike real requests, so it waits for A.

**Data.** SNIPS (CC0), seven kinds. Steps 7 and 7c used 697 of the 700
validation requests, so the test is new: 100 requests per kind (700) drawn from the training
files with a fixed seed. Left out of the draw: the 70 development requests, the
ten prompt examples per kind and any text that also occurs in the validation
files. Requests with the same text as a test request are removed from training.
The unlabelled pool is 500 other training requests per kind (3,500), in a fixed
order, so that smaller sizes are subsets of larger ones.

**Teacher.** Qwen2.5-7B-Instruct Q4_K_M (the files and hashes of Step 5d) with
the prompt and the ten human-labelled examples per kind of Step 7b, unchanged.
Nothing is tuned, so no development run is needed. Greedy decoding, CPU only.

**From answers to marks.** The teacher writes values, and the tagger needs
positions. Each value is matched to the request ignoring case, on word
boundaries, longest value first, first free place wins. A value that is not
found is dropped and counted. A request left with no value is kept as one with
no fields.

**Systems**, all told the kind of request, as in Step 7:

| name | trained on, per kind | purpose |
| --- | --- | --- |
| `teacher` | ten examples in the prompt | what is being copied |
| `human-10` | the ten human labels | what the user has at the start |
| `self` | the ten, plus 500 labelled by `human-10` | does the large model matter? |
| `distilled` | the ten, plus 500 labelled by the teacher | the system under test |
| `human` | the ten, plus the same 500 with human labels | the target |
| `human-matched` | as `human`, but passed through the matching step | cost of the matching alone |

`distilled` and `human` are also trained with 50, 100 and 200 requests per kind.
Tagger: 8 epochs, as before, with five training seeds.

**Measure.** Micro-F1 on exact values, ignoring case, as in Step 7; the teacher
is scored after the source check. For the taggers, counts are added up over the
five seeds. Intervals are 95%, from 10,000 paired resamples of the test
requests.

### Rule

**Primary:** F1 of `distilled` minus F1 of `human`, at 500 per kind. **The labels
are good enough if `distilled` is less than 5 points behind.** This is the limit
used in Steps 7 and 7b, applied to the measured difference; the interval is
reported beside it.

- **Met:** recommend labelling with the 7B model where unlabelled requests
  exist, and plan part B.
- **Not met:** keep the advice of Step 7b. Part B is not started, because
  invented requests would carry the same labelling mistakes and more.

Secondary, none of which changes the decision:

1. `distilled` minus `teacher`: does the copy keep up with the original?
2. `distilled` minus `self`: if it is near zero, the large model added nothing.
3. How many human labels per kind `distilled` is worth, read off the `human`
   curve.
4. `human` minus `human-matched`: how much of the gap is the matching step.
5. The teacher's own F1 on the pool, and which fields it gets wrong.
6. Cost: labelling time, peak RSS, and tagger time per request.

### Predictions

Written before any run; they are guesses. `distilled` lands between 0.85 and
0.89, about 4 to 6 points behind `human`, so the rule could go either way. It
does not pass the teacher. `self` gains less than 5 points over `human-10`. The
matching step costs less than 1 point.

### Cost and setup

- 4,200 teacher requests (3,500 to label, 700 to score). At the 9.7 s per
  request of Step 7b, on two Xeon cores, that is about 11 hours. The M3 has not
  been timed: the first 20 development requests are used for timing only. The
  run saves as it goes and can be stopped and resumed.
- The model file is 4.7 GB and peak RSS was about 6 GiB in Step 7. The Mac has
  16 GB of memory and had 11 GB of free disk on 2026-12-28, so space is tight.
- `llama-cpp-python` 0.3.38, the version of Step 5d.

**Change of machine, 2026-12-29, before any test or pool request was labelled.**
The timing check on the Mac (Apple M3, 16 GB) was stopped after 12 minutes with
the 20 development requests unfinished: memory was short and the system was
swapping. The labelling moves to a free Kaggle CPU notebook, listed by Kaggle
with 4 CPU cores and 30 GB of memory. The model files, prompt, examples,
decoding, data split and rule are unchanged. Scoring stays on the Mac.
Timings will describe the Kaggle machine, whose processor is recorded with the
labels.

For anyone repeating this on a Mac: `llama-cpp-python` 0.3.38 switches Metal on
in its own `CMakeLists.txt` and ignores `-DGGML_METAL=off`. A CPU-only build
needed that line changed.

### Known limits

- SNIPS has been public for years, so the teacher may have seen it in training.
  This cannot be checked, and it would flatter the teacher's labels.
- The test requests come from the same collection as the pool. Other wording
  would be harder for both taggers.
- One teacher, one data set, one set of ten examples, English only.
- The test requests were training data in Steps 7 to 7e. All taggers here are
  trained afresh without them, but the choice of features and epochs was made
  when they were in use.

### Results

700 test requests, five training seeds per tagger. F1 on exact values, ignoring
case. All 4,200 answers held readable JSON and none reached the 256-token limit.

| system | F1 |
| --- | ---: |
| `human`, 500 per kind | 0.917 |
| `human-matched`, 500 per kind | 0.915 |
| `teacher` (Qwen2.5 7B, ten examples) | 0.868 |
| `distilled`, 500 per kind | 0.843 |
| `human-10` | 0.467 |
| `self`, 500 per kind | 0.466 |

Requests per kind, added to the ten human-labelled examples:

| labels from | 50 | 100 | 200 | 500 |
| --- | ---: | ---: | ---: | ---: |
| humans | 0.763 | 0.829 | 0.875 | 0.917 |
| the 7B model | 0.723 | 0.767 | 0.807 | 0.843 |

| comparison, 500 per kind | difference in F1 | 95% interval |
| --- | ---: | --- |
| **`distilled` minus `human` (primary)** | **-0.075** | -0.087 to -0.062 |
| `distilled` minus `teacher` | -0.025 | -0.042 to -0.009 |
| `distilled` minus `self` | +0.376 | +0.352 to +0.401 |
| `self` minus `human-10` | -0.001 | -0.014 to +0.013 |
| `human` minus `human-matched` | +0.002 | -0.002 to +0.006 |

**Decision, by the rule fixed beforehand: not met.** The whole interval lies
beyond the 5-point limit. The advice of Step 7b stands, and part B is not
started.

Secondary findings:

- **What the labels are worth.** `distilled` at 500 per kind scores like about
  133 human labels per kind, the first ten included. This is read between two
  points of the human curve and has no interval.
- **The large model did matter.** The small tagger labelling for itself gained
  nothing over its ten examples.
- **The matching step is not the cause.** Human labels passed through it lost
  0.2 points. It dropped 208 of the teacher's 8,970 values.
- **The teacher's own labels** scored F1 0.865 on the pool, with 2,258 of 3,500
  requests entirely right.
- **Cost.** Labelling took a median of 8.0 s per request and 8.1 hours for the
  3,500 pool requests, with a peak RSS of 7.9 GiB. Training the seven taggers of
  `distilled` took 13 s, and marking a request 0.4 ms. The teacher ran on Kaggle
  (4 Xeon cores at 2.20 GHz) and the taggers on an Apple M3, so the times do not
  give a ratio.

### Where the labels differ

**NOTE:** this breakdown was made after the result was known. It describes the
pool and changes nothing above.

Counting every field that either side marked in the 3,500 pool requests, 7,769
values agree and 2,095 do not:

| disagreement | values |
| --- | ---: |
| the teacher left out a field humans marked | 1,034 |
| the teacher marked a field humans did not | 723 |
| same field, one value contained in the other | 302 |
| same field, different value | 36 |

- In 409 cases the teacher found text that humans had marked, but gave it another
  field name.
- Humans often mark the plain word "restaurant" as the type of restaurant. The
  teacher left it out 120 times. For "Kerasotes Theatres" humans mark one name;
  the teacher split it into a name, "Kerasotes", and a type, "Theatres".

### Interpretation

Plain misreadings look rare: only 36 values were a different text in the same
field. Many of the other disagreements look like the annotators' own habits,
which ten examples do not teach. This is a reading of the counts and of a few
examples, not a test. If it is right, the F1 of `distilled` is partly a measure
of agreement with SNIPS, and a stricter description of the fields might close
some of the gap. That has not been tried.

The result does not say that such labels are useless. From the same ten human
examples per kind, they raised the tagger from 0.467 to 0.843, close to the
teacher and without needing it at run time. They do not replace a few hundred
human labels.

### Predictions against results

| prediction | result |
| --- | --- |
| `distilled` between 0.85 and 0.89 | wrong: 0.843 |
| 4 to 6 points behind `human` | wrong: 7.5 |
| does not pass the teacher | right: 2.5 points behind |
| `self` gains less than 5 points | right: no gain |
| matching costs less than 1 point | right: 0.2 |

### Reproduce

Raw results: `results/distillation_benchmark-20261229T222930Z.json` and
`results/distillation-labels.jsonl` (SHA-256 `367024fe5a78...`), both gitignored.
Labels were written at `8b28229` and scored at `1dddca7`; the driver and `src/`
are identical in the two.

```bash
python experiments/distillation_benchmark.py label MODEL.gguf
python experiments/distillation_benchmark.py score
```

## Step 14: our classifier against System Zero

**Status: DONE on 2026-12-29. The rule of part A is not met.** System Zero as shipped
is 3.0 points ahead of our classifier; the limit was 2. The plan below was approved
on 2026-12-29 and fixed by the commit that adds
`experiments/system_zero_benchmark.py` (`3f62ab3`), before any test request was
scored. The driver was tried on 292 validation requests, with the scores hidden.
What changed between the approval and that commit is listed under "Changes before
the run". Results follow the plan.

### Question

System Zero 0.11.0 (Semantic Router Labs) does what the classifier of Step 3c
does: it chooses an option from a list, with a probability, on one CPU core and
without a neural network. Is there still a reason for this project to have its
own classifier? And does System Zero know better when it is wrong?

### Related work and novelty

Nothing here is claimed as new. Both systems count words: ours is naive Bayes,
and System Zero combines counted rules, naive Bayes and hand-written modules.
Two recent papers are close to the question (abstracts read on 2026-12-29, not
the full papers):

- Rafe and Das, "Benchmarking System One decision models against trained
  classifiers and language models for automated decision gates", 2026,
  https://arxiv.org/abs/2610.00346. Trained classifiers won on nearly all
  labelled benchmarks. A first stage trained on intents, passing on to a 31B
  model, reached that model's accuracy. This differs from Step 7e, where passing
  on made results worse; the task and the larger model are different too.
- Stekel, "Joint or Per-Option? Compact Encoders for Closed-Set Decisions from 17
  Million to 1 Billion Parameters", 2026, https://arxiv.org/abs/2610.30970, on
  how small a neural decision model can be.

What is left for this step is a measurement on the same requests, with the same
training data, scoring and machine.

### What was read first

Read on 2026-12-29: System Zero's package page, website and setup guide, and the
public code of the Decision Index, the benchmark it reports. Its package was not
downloaded.

- **The 82.1 it reports for CLINC150** is macro-F1 over 151 options, adjusted for
  chance, on 5,500 requests: the 4,500 test requests plus 1,000 out-of-scope ones.
  The benchmark code pins the same data file as ours, by SHA-256. Undoing the
  adjustment gives a macro-F1 of about 0.822.
- **Our 0.8751 is an accuracy** on the 4,500 requests alone, with 150 options and
  no "out of scope". It is an easier task, so the two still cannot be compared
  directly. This step puts both on the 5,500.
- **Training data.** Its authors say that CLINC150 "train[s] on [its] own training
  splits", that the data was cleaned of evaluation sets, and that a leak screen
  runs on what they ship. This is their statement and has not been checked.
- **Wording matters.** Its rules depend on how a question is asked, so the
  benchmark's exact wording is used.
- **Licence.** The code is Apache 2.0. The rule tables have their own terms: 37.6%
  of their training questions come from sources flagged as non-commercial,
  share-alike, of unknown licence, or written by a model or a machine. This step
  runs the package locally and passes on none of it.

### Method

**Data.** CLINC150, the file of Step 3c, now with its out-of-scope requests as a
151st label, `oos`:

| part | in scope | out of scope | used for |
| --- | ---: | ---: | --- |
| training | 15,000 | 100 | training `bayes`, `softmax` and `pack` |
| validation | 3,000 | 100 | cut-offs for passing on; the leak check |
| test | 4,500 | 1,000 | the result, scored once |

19 test requests also occur in the training part once case and punctuation are
ignored. They stay in, as in the public benchmark, and the result is also given
without them.

**Systems.**

| name | what it is | trained on |
| --- | --- | --- |
| `bayes` | Step 3c naive Bayes, alpha 0.05, unchanged | the 15,100 training requests |
| `softmax` | Step 3d softmax regression, no penalty, 300 iterations (secondary) | the same |
| `zero` | System Zero 0.11.0 as shipped | its authors' data, which include CLINC150 |
| `pack` | a System Zero pack with default settings | the same 15,100 requests |

Nothing is tuned for this step. `pack` against `bayes` compares the methods;
`zero` against `bayes` compares what a user gets without any training.

**Wording for `zero`:** as in the Decision Index code at `25c6ec7`: an empty state,
"Classify the intent of this user request, or choose out of scope if none
applies:", a line break and the request, with options `option_0` to `option_150`
in alphabetical order of their labels. `pack` gets the request as the state and
the same sentence as its question.

### Checks before the result counts

1. **Package.** Version 0.11.0, wheel SHA-256
   `036ccb55a4ecdd0e50552c9828a95e6644270d1c8354b21936cae4edc3f0cd65`. Installed in
   its own environment, never as a dependency of this project. `NOTICE` and
   `DATA_SOURCES.md` are read in full. The run itself has no network access.
2. **Same set-up as its authors.** `zero` must reach a macro-F1 within 0.01 of
   0.822. If not, the set-up is examined and the reason recorded before anything
   is compared. The answers of the other systems are not looked at until then.
3. **Leak check.** If `DATA_SOURCES.md` names CLINC150 test requests, or `zero` is
   more than 3 points more accurate on in-scope test than on in-scope validation
   requests, its result is reported but leaves the rule. Passing does not prove
   that there was no leak.

### Changes before the run

Made after the approval, when the installed package was read, and before any test
request was scored. The systems, the measures and the rules are unchanged.

- **`zero` was also trained on validation requests.** `DATA_SOURCES.md` lists
  "CLINC150 (clinc_oos), train and validation". So the accuracy comparison in check
  3 is a weaker test than planned, and the cut-off of `zero` in the secondary
  measures may be too optimistic. `bayes` and `pack` do not see validation requests
  in training.
- **`zero` has rules for the benchmark's exact sentence**, counted from 16,428
  questions, of which 1,971 are out of scope. CLINC150 has 200 out-of-scope requests
  outside its test part, so the others came from somewhere else.
- **A stronger leak check was added, and it found no sign of test requests.** It
  takes every word, word pair and word piece that occurs in at least five requests
  of one part of CLINC150 and nowhere else in the parts compared, and looks it up
  among the rules for this question. Of those found only in training, 606 of 698
  (87%) are there. Of those found only in the in-scope test, 2 of 66 are, and only
  in the out-of-scope test, 4 of 14. With at least three requests, the figures are
  1,151 of 1,943, 8 of 207 and 10 of 119. This covers the rules for this question
  and is evidence, not proof. The script was a one-off and is not in the repository.
- The run has no network: macOS blocks it for the process.

### Part A: choosing the kind

**Primary:** macro-F1 over the 151 labels on the 5,500 test requests, as
`bayes` minus `pack` and `bayes` minus `zero`. Intervals are 95%, from 10,000
paired resamples of the requests.

**Rule: keep our own classifier if it is less than 2 points behind both.** The
limit is tighter than the 5 points of Steps 7 to 11. There, a small loss bought a
much smaller model. Here both are small and fast, so there is little to buy.

- **Met:** keep `bayes` as the project's classifier. If it is also ahead of either
  one with the whole interval above zero, say so for this data set only.
- **Not met:** stop developing a classifier here. Recommend whichever System Zero
  form won, with its licence terms, and spend the effort on copying exact fields,
  which its pages do not offer.

### Part B: knowing when it is wrong

**Primary:** AUROC of the top probability for telling right answers from wrong
ones, as in Step 10, for `bayes` and `pack`. System Zero's own guide says to
distrust an answer that rests on no rule, so those answers rank as least sure.

**Rule:** the definition of Step 10, 1 minus the top probability, stays unless
`pack` is at least 0.02 better with the whole interval above zero. If it is, plan
a test of its kind of confidence, the lower end of a rule's past record, on our
own predictor. AUROC here compares whole systems that make different mistakes, so
a win would be a reason for that test and not an answer.

### Secondary, none of which changes a decision

1. Accuracy: overall, in scope, and on out-of-scope requests.
2. **Passing on in practice.** For each system, the lowest cut-off whose kept
   answers on validation are right at least 90% of the time by the Wilson lower
   bound, the method of System Zero's own guide. Then, on test: the share kept and
   its accuracy.
3. The same AUROC for `zero` and `softmax`.
4. `zero` with one plain wording, "What is the intent of this request?", to show
   how much the wording matters.
5. The result without the 19 repeated requests.
6. **Cost**, on the Apple M3 with the same Python, one process, one request at a
   time: median and 95th percentile time; time from a new process to its first
   answer (median of five); peak RSS; size on disk; training time. `bayes` is timed
   without numpy, since System Zero does not use it, and with numpy beside it.

### Predictions

Written before any run; they are guesses. `bayes` reaches a macro-F1 between 0.80
and 0.85 and is within 2 points of both, so the rule is met, narrowly. `pack` does
not beat `zero`. All systems miss most out-of-scope requests, because 100 examples
are few. The two AUROC values are within 0.02. `bayes` starts faster and uses
less memory than `zero`.

### Cost and setup

- One download from PyPI, about 7 MB, with no dependencies; it takes 60 MB on disk
  once unpacked. No large model and no Kaggle.
- The run time has not been measured. System Zero's own figure is 0.3 ms per
  question, and `softmax` took 49 s to train in Step 3d.

### Known limits

- One data set, in English, with short requests.
- The 4,500 in-scope test requests were scored in Steps 3c to 3e. The settings of
  `bayes` and `softmax` were chosen on validation, but the choice of method was
  made with those results known. System Zero's authors also report on these
  requests, so neither side is new to them. The 1,000 out-of-scope requests have
  not been used in this project.
- System Zero answers many other kinds of question. A result on intents says
  nothing about those.
- Its live benchmark is edition 0.4.1; the code read here goes up to 0.3. Check 2
  would show a difference in wording that matters.

### Results

`zero` reached a macro-F1 of 0.8225, against about 0.822 from its authors' own
figure, so check 2 passed. Its in-scope accuracy was 0.876 on test and 0.884 on
validation, so check 3 passed as well and `zero` stays in the rule.

| system | macro-F1 | accuracy, all | accuracy, in scope | out-of-scope requests found | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `zero` | 0.823 | 0.788 | 0.876 | 39.5% | 0.861 |
| `softmax` | 0.822 | 0.761 | 0.888 | 19.0% | 0.907 |
| `bayes` | 0.792 | 0.729 | 0.875 | 7.1% | 0.913 |
| `pack` | 0.768 | 0.701 | 0.852 | 1.7% | 0.778 |

| comparison | difference | 95% interval |
| --- | ---: | --- |
| **macro-F1, `bayes` minus `zero` (primary)** | **-0.030** | -0.039 to -0.022 |
| **macro-F1, `bayes` minus `pack` (primary)** | **+0.024** | +0.015 to +0.033 |
| macro-F1, `bayes` minus `softmax` | -0.030 | -0.039 to -0.021 |
| **AUROC, `bayes` minus `pack` (primary)** | **+0.135** | +0.122 to +0.148 |
| AUROC, `bayes` minus `zero` | +0.052 | +0.041 to +0.063 |

**Decision, part A: not met.** `bayes` is more than 2 points behind `zero`. By the
rule, this project stops developing its own classifier and recommends System Zero as
shipped for choosing a kind, with its licence terms. The effort goes to copying exact
fields.

**Decision, part B: the definition of Step 10 stays.** `pack` was not better at
knowing when it is wrong; it was clearly worse.

Cost, on an Apple M3 with Python 3.14.3, one request at a time:

| | `bayes` | `pack` | `zero` |
| --- | ---: | ---: | ---: |
| median time per request | 0.18 ms | 0.54 ms | 1.50 ms |
| 95th percentile | 0.28 ms | 0.59 ms | 2.11 ms |
| new process to first answer | 0.07 s | 0.14 s | 1.00 s |
| peak RSS | 39 MiB | 59 MiB | 493 MiB |
| size on disk | 0.23 MB | 1.3 MB | 61 MB |
| training time | 0.03 s | 11.6 s | done by its authors |

Loading only the rules it needs, `zero` gave its first answer after 0.28 s and peaked
at 313 MiB. The size of `pack` leaves out the package that runs it, and that of
`bayes` leaves out this project's code. System Zero's own figure of 0.3 ms is for
its public benchmark as a whole; this question has 151 options.

Other secondary results:

- **Wording.** With the plain question, `zero` scored 0.823, the same. The concern
  that wording would matter did not show here.
- **Repeated requests.** Leaving out the 19 repeats moved no score by more than 0.001.
- **Passing on.** The cut-offs chosen on validation for 90% right kept 82% of the
  requests for `bayes`, 85% for `softmax` and 86% for `zero`, but only 85%, 85% and
  86% of the kept answers were right. None reached the 90%. No cut-off worked for
  `pack`.

**PENDING:** the time of `bayes` with numpy, in the plan as an extra figure, was not
measured in this step. Step 3c has it for 150 options.

### Where the gap comes from

**NOTE:** this was worked out after the result was known and changes nothing above.

- **On requests that belong to a kind, `bayes` and `zero` are level.** `zero` alone
  was right on 194 of the 4,500, and `bayes` alone on 190.
- **The gap is in the out-of-scope requests.** `zero` found 395 of 1,000 and `bayes`
  71. The rules of `zero` for this question were counted from 1,971 out-of-scope
  examples; `bayes` had 100.
- **With the same training data, `bayes` won.** It beat `pack`, System Zero's method
  trained on the same requests with default settings, by 2.4 points.

### Interpretation

The shipped System Zero appears to win through its training data rather than its way
of counting. That is a reading of the points above, not a test: a test would train
`bayes` with as many out-of-scope examples.

The rule did not foresee this. It treats "System Zero wins" as one case, but there
are two. For a kind of question that System Zero already covers, using it is better.
For someone's own categories and own labels, what they would build is a pack, and
there our classifier was more accurate, faster and a better judge of its own
mistakes. The result of the rule stands as written; what the author decided about
this difference is below.

`softmax`, also this project's, matched `zero` (0.822 against 0.823). It was
secondary, so it does not change the decision either.

The cut-offs failed for a plain reason: 3% of the validation requests are out of
scope, against 18% of the test requests. A cut-off chosen on one mix does not carry
over to another. This matters for any design that passes unsure requests on.

### The author's decision

Taken on 2026-12-30, after the results were known. **It departs from the rule**, which
said to stop developing a classifier here.

- **Questions that System Zero already covers:** recommend System Zero as shipped,
  with its licence terms.
- **People's own categories and labels:** keep `bayes`.

The reason is the comparison with `pack`: 2.4 points ahead on the same training data.
That is one data set and System Zero's default settings, so it supports keeping
`bayes` and does not show that it is better for own labels in general.

### Predictions against results

| prediction | result |
| --- | --- |
| `bayes` between 0.80 and 0.85 | wrong: 0.792 |
| within 2 points of both, rule met | wrong: 3.0 behind `zero` |
| `pack` does not beat `zero` | right: 5.4 points behind |
| all miss most out-of-scope requests | right: the best found 39.5% |
| AUROC of `bayes` and `pack` within 0.02 | wrong: 0.135 apart |
| `bayes` starts faster and uses less memory than `zero` | right |

### Reproduce

Raw results, gitignored: `results/system-zero-check-20261230T015443Z.json`,
`results/system-zero-score-20261230T015642Z.json` and
`results/system-zero-cost-20261230T015834Z.json` (times in the names are UTC).

```bash
python experiments/system_zero_benchmark.py check
python experiments/system_zero_benchmark.py score
python experiments/system_zero_benchmark.py cost
```
