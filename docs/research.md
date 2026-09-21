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
