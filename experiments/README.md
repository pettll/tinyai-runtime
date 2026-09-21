# Experiments

This directory contains intentionally disposable research code.

The current experiment is a first-order Markov bit predictor:

```text
P(bit_t | bit_(t-1))
```

Its purpose is to establish a cheap baseline before introducing neural models.

A positive result does not establish that bit-level neural models are useful. A negative result is also valuable because it establishes the amount of exploitable structure at this representation.
