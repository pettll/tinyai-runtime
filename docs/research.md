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
