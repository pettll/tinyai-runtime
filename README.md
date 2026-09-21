# TinyAI Runtime

**A CPU-first research prototype for useful AI primitives that fit on ordinary local machines.**

## Vision

The project investigates a simple question:

> Can useful AI be expressed as small predictive primitives rather than as a large token-generating LLM?

The initial deployment constraint is intentionally strict:

- CPU only; no GPU required
- less than 12 GB total system memory
- target <2 GB for the runtime + model, with smaller targets preferred
- local/offline execution
- explicit measurements of RAM, latency and accuracy
- structured outputs wherever possible
- model-vendor independent API

This is not initially a "tiny ChatGPT". It is an investigation into a different abstraction layer.

## The core idea

A conventional language model can be viewed as:

```text
P(next token | context)
```

But a token is an engineering representation, not a fundamental unit of information.

This project compares:

```text
P(next decision | state)
P(next label   | state)
P(next character | context)
P(next byte      | context)
P(next bit       | context)
```

The smallest possible digital prediction unit is a bit:

```text
P(bit = 1 | previous bits)
```

The bit experiment is deliberately exploratory. A smaller alphabet does not automatically mean a faster system because it requires more sequential predictions.

The larger hypothesis is:

> The best local AI system may choose the smallest useful predictive primitive for each task instead of using a general-purpose generative model for everything.

## Why local AI?

Local inference provides:

- privacy
- offline operation
- predictable cost
- low network dependency
- easier deployment inside restricted environments
- potentially lower latency for small workloads

Quantizing an existing LLM is useful, but it does not answer the architectural question:

> Do we need a general LLM for this particular task at all?

TinyAI starts from the task and works upward.

## MVP

### 1. Decision primitive

The first public API is:

```python
from tinyai import DecisionModel

model = DecisionModel()

result = model.predict(
    "My card was charged twice.",
    ["billing", "technical support", "sales"],
)

print(result.choice)
print(result.probabilities)
```

Expected shape:

```text
choice = billing

probabilities = {
    billing: ...,
    technical support: ...,
    sales: ...
}
```

The included implementation is a deterministic reference baseline. It is intentionally simple and should not be mistaken for a production classifier.

### 2. Representation layer

The runtime has representations for:

- bytes
- bits

The representation layer is independent from the predictor so experiments can compare different units without changing the public runtime.

### 3. Bit experiment

`experiments/bit_prediction.py` implements a first-order Markov predictor:

```text
P(bit_t | bit_(t-1))
```

It measures:

- next-bit accuracy
- cross entropy in bits
- sequence length

This is a scientific baseline, not the proposed final architecture.

### 4. Tests

The repository contains tests for:

- probability normalization
- decision validation
- bit round trips
- byte round trips

## Architecture

```text
+-------------------------------------------------------+
|                    APPLICATION                        |
+---------------------------+---------------------------+
                            |
+---------------------------v---------------------------+
|                    TinyAI Runtime                     |
|                                                       |
|  predict()  classify()  score()  verify() (future)   |
+---------------------------+---------------------------+
                            |
+---------------------------v---------------------------+
|                 Predictor Interface                  |
|                                                       |
|  Decision | Sequence | Byte | Bit | Future backends  |
+---------------------------+---------------------------+
                            |
+---------------------------v---------------------------+
|                 Representation Layer                 |
|                                                       |
|   semantic | token | char | byte | bit               |
+---------------------------+---------------------------+
                            |
+---------------------------v---------------------------+
|                 CPU Execution Layer                  |
|             Python baseline -> native later          |
+-------------------------------------------------------+
```

### Key architectural rule

**Representation must not be coupled to prediction.**

The runtime should eventually support:

```python
predictor.predict(state, representation)
```

rather than assuming that every model is a token model.

## The bit question

Suppose the input is:

```text
hello
```

UTF-8 encodes this as 40 bits.

A token model might need only a few predictions.

A bit model needs 40 sequential predictions.

Therefore:

```text
small output alphabet
        !=
automatically cheaper inference
```

The research question is whether the cheapness of each binary prediction, parallelism, compression and model size can compensate for the longer sequence.

### The metric that matters

For a binary predictor:

```text
H = -1/N * sum(log2(P(correct bit)))
```

A random balanced predictor has:

```text
H = 1 bit / bit
```

If a model gets substantially below 1 bit/bit, it has discovered statistical structure.

But **cross entropy alone is insufficient**. Every experiment must also report:

- wall-clock latency
- memory
- model size
- number of sequential steps
- CPU architecture

## Hierarchical prediction

The longer-term idea is not necessarily "everything should be bits".

Instead:

```text
                     input/state
                          |
                     predictor
                          |
             +------------+------------+
             |            |            |
          concept       byte          bit
             |            |            |
          confident    uncertain     very uncertain
             |            |            |
             +------------+------------+
                          |
                       result
```

A future hierarchical predictor could select a representation based on uncertainty.

For example:

```text
semantic prediction -> "billing"
```

may be sufficient for a routing task.

For another task:

```text
byte prediction -> uncertain
              |
              v
         bit refinement
```

could be used.

## What success means

The first success criterion is **not** beating GPT.

A useful result would be:

> A model below 500 MB that solves a defined classification/routing/verification task with useful accuracy, CPU-only inference and sub-100 ms latency on ordinary hardware.

A stronger result would be:

> A collection of small primitives can replace a general LLM for a meaningful class of local enterprise automation tasks.

A research result would be:

> Adaptive representation selection produces a better accuracy/latency/memory frontier than a fixed representation.

## Non-goals

The MVP will not attempt to build:

- a chatbot
- a general autonomous agent
- a GPU runtime
- a cloud API
- a frontier LLM
- a huge training corpus
- a token-compatible LLM replacement

## Repository

```text
tinyai-runtime/
├── README.md
├── pyproject.toml
├── .gitignore
├── LICENSE
├── src/
│   └── tinyai/
│       ├── __init__.py
│       ├── decision.py
│       ├── representations.py
│       └── metrics.py
├── tests/
│   ├── test_decision.py
│   └── test_representations.py
├── experiments/
│   ├── README.md
│   └── bit_prediction.py
└── docs/
    ├── research.md
    └── roadmap.md
```

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m tinyai.decision
python experiments/bit_prediction.py
```

Python 3.10+ is the target.

## Engineering philosophy

Prefer:

- tiny dependencies
- standard Python first
- CPU-first algorithms
- explicit benchmarks
- reproducible experiments
- small interfaces
- simple reference implementations before optimization

Avoid:

- hidden network calls
- telemetry
- GPU-only improvements
- unexplained benchmark claims
- premature native optimization
- vendor-specific APIs in the core

## Roadmap

### Phase 0 — foundation
- [x] runtime skeleton
- [x] decision API
- [x] byte/bit representations
- [x] tests
- [x] bit baseline

### Phase 1 — benchmark
- [ ] public text classification dataset
- [ ] unigram/Markov baselines
- [ ] character model
- [ ] byte model
- [ ] tiny neural baseline
- [ ] RAM/latency benchmark

### Phase 2 — bit research
- [ ] longer-context Markov model
- [ ] tiny neural bit predictor
- [ ] entropy measurements
- [ ] bit vs byte comparison
- [ ] parallel multi-bit prediction

### Phase 3 — hierarchy
- [ ] coarse-to-fine representations
- [ ] uncertainty-based refinement
- [ ] adaptive representation selection

### Phase 4 — runtime
- [ ] serialization
- [ ] streaming inference
- [ ] memory budgets
- [ ] deterministic mode
- [ ] optional Rust/C++ backend

### Phase 5 — application
Choose one narrow real-world workload such as:

- support routing
- log classification
- CI/CD change-risk classification
- document routing
- local intent detection

## Research questions

1. What is the smallest useful AI primitive?
2. When does structured prediction outperform generation for local tasks?
3. When does byte prediction beat character prediction?
4. Can bit prediction become useful when semantically conditioned?
5. Can a predictor choose its own representation?
6. How much generalization can a 10–100 MB model achieve?
7. Can multiple tiny models beat one larger model on resource-constrained tasks?
8. Can AI primitives eventually look more like OS syscalls than chat prompts?

## Existing work

The project should build on and benchmark against:

- local runtimes such as llama.cpp
- low-bit model research such as BitNet
- language-model-as-compression research
- probabilistic programming
- small language models
- byte/character language models
- knowledge distillation
- AI agent operating-system research

Any eventual novelty must come from measured results and architecture, not from terminology.

## Current thesis

> **Build the smallest useful predictive primitive, measure it ruthlessly on CPU, and add complexity only when measurements justify it.**
