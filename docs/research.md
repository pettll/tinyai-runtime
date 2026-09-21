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
  Python 3.14.3, numpy 2.5.3, tinyai 0.1.0, commit `53d2729`.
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
  Python 3.14.3, numpy 2.5.3, tinyai 0.1.0, commit `8879658` (plus the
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
