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
Seed 20250921. Provenance: the first run (`results/model_resolution_benchmark-20260921T191626Z.json`) recorded base commit `d9d0aaa`; the Step 2b sources were uncommitted at the time and were committed immediately afterwards (see `docs/timeline.md`). Two further runs (base commits `c8f644e` and later) reproduced every non-timing number identically. Count-based byte models only, orders N = 2 to 6, additive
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
Python 3.14.3, numpy 2.5.3, git commit `42c2567`. Seed 20250921, recorded for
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
macOS-26.6-arm64, Python 3.14.3, numpy 2.5.3, git commit `e71b7d7`.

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
