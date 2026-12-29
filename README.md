# TinyAI Runtime

**A CPU-first research prototype for useful AI primitives that fit on ordinary local machines.**

## Research record

Every result in this repository was planned before it was run. The plan, its
threshold and its predictions were committed to git first, so the order can be
checked in the history.

| what | where |
| --- | --- |
| lab notebook, step by step | `docs/research.md` |
| chronology with the commit behind each event | `docs/timeline.md` |
| how experiments are planned, run and written up | `docs/protocol.md` |
| datasets, licences and checksums | `docs/datasets.md` |
| what is done and what is next | `docs/next-steps.md` |
| blog-ready write-ups | `docs/articles/` and <https://tinyai.pettll.net> |

To reproduce a result: install (`python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev,experiments]"`),
fetch its data with the matching `scripts/fetch_*.py` (each checks a pinned
revision or checksum), then run the experiment script named in its notebook
entry. Raw result files are written to `results/`, which is not committed.

## Technical report

Steps 7 to 7f are written up in a technical report, with the raw results and a copy
of the code as it was at publication:

> Müller, P. (2026). *A few hundred labels beat a 7B model: small span taggers for
> field extraction on a CPU*. Zenodo. <https://doi.org/10.5281/zenodo.25730443>

To cite the report, use the reference above. To cite the software, see `CITATION.cff`.

## Core concept

> **TinyAI is exploring whether AI can be treated as a computational substrate rather than a model.**
>
> A model is one implementation of prediction. A predictor is the abstraction. An AI syscall is the interface. An AI type system defines what is being predicted. A universal predictive substrate provides the common computational layer. A runtime executes it locally. An AI OS could eventually build higher-level state, memory, tools, identity and policy on top of these primitives.
>
> The project starts at the bottom, with tiny CPU-only predictors and bit-level prediction, and works upward. The objective is to discover how far useful intelligence can be pushed towards the smallest possible computational primitive.

This is a hypothesis under test, not a description of what exists. The conceptual stack, with the implementation status of each layer:

```text
AI OS                            not started, out of scope
AI type system                   concept only
AI syscalls (predict, decide...) concept only (DecisionModel.predict is the only prototype)
AI runtime                       concept only
Universal predictive substrate   hypothesis under test
Predictors                       partly built (DecisionModel baseline, N-gram predictor)
Representation (byte, bit)       built
CPU / RAM
```

The MVP deliberately implements only the bottom layers. Each layer above is added only when measurements from the layers below justify it. Full explanation, vocabulary and open questions: [docs/concepts.md](docs/concepts.md).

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
    "I need help with billing",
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

The included implementation is a deterministic reference baseline that performs lexical-overlap matching: it counts feature overlap between the input text and label text, with a small bonus for longer labels. This baseline works only when the input shares words or trigrams with the label text; it will fail on inputs such as "My card was charged twice." until a real benchmark model exists. It is intentionally simple and should not be mistaken for a production classifier.

### 2. Representation layer

The runtime has representations for:

- bytes
- bits

The representation layer is independent from the predictor so experiments can compare different units without changing the public runtime.

### 3. Bit experiment

`experiments/ngram_benchmark.py` compares count-based N-gram predictors over bits and over bytes on a held-out slice of enwik8:

```text
P(bit_t  | previous N bits)     N = 0, 1, 2, 4, 8, 16 (also with bit position in the byte)
P(byte_t | previous N bytes)    N = 0 to 5
```

It reports cross entropy (bits per bit and bits per byte), accuracy, latency, peak memory, model size, the fraction of unseen contexts and the number of sequential steps, and writes raw JSON to `results/`. Setup, results and caveats are in [docs/research.md](docs/research.md). This is a scientific baseline, not the proposed final architecture.

`experiments/hierarchical_benchmark.py` then tests adaptive resolution: a cheap byte model decides, from its own uncertainty, when to escalate to a second model. The gate works; escalating to a bit model did not pay on this corpus. See Step 2 in `docs/research.md`.

`experiments/model_resolution_benchmark.py` (Step 2b) then varies model complexity within bytes: gating and adaptive mixing of orders N=4 to N=6 against a plain N=2..6 context-mixing reference. Negative result: plain context mixing (an established technique) beat every adaptive variant. See Step 2b in `docs/research.md`.

### 4. Tests

The repository contains tests for:

- probability normalization
- decision validation
- bit round trips
- byte round trips
- N-gram predictor behaviour (normalisation, determinism, unseen contexts)
- resource metrics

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
- an AI OS (a possible far-future layer, explicitly out of scope for the MVP)

## Repository

```text
tinyai-runtime/
├── README.md
├── pyproject.toml
├── .gitignore
├── LICENSE           (Apache License 2.0)
├── NOTICE
├── CITATION.cff
├── src/
│   └── tinyai/
│       ├── __init__.py
│       ├── __main__.py
│       ├── decision.py
│       ├── representations.py
│       ├── ngram.py
│       ├── hierarchy.py
│       └── metrics.py
├── tests/
│   ├── test_decision.py
│   ├── test_representations.py
│   ├── test_ngram.py
│   ├── test_hierarchy.py
│   ├── test_model_resolution.py
│   └── test_metrics.py
├── experiments/
│   ├── README.md
│   ├── ngram_benchmark.py
│   ├── hierarchical_benchmark.py
│   └── model_resolution_benchmark.py
├── docs/
│   ├── research.md
│   ├── concepts.md
│   ├── roadmap.md
│   ├── datasets.md
│   └── next-steps.md
└── scripts/
    └── fetch_corpus.py
```

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,experiments]"
pytest
python -m tinyai
python scripts/fetch_corpus.py
python experiments/ngram_benchmark.py
python experiments/hierarchical_benchmark.py
python experiments/model_resolution_benchmark.py
```

Python 3.10+ is the target.

## Shorten JSON for a language model

`tinyai-compact` rewrites JSON in fewer tokens and loses nothing. Each result is
decoded and compared with the input before it is printed.

```bash
pip install -e .
tinyai-compact reply.json --stats          # shortest form that decodes back exactly
tinyai-compact reply.json --layout json    # compact JSON only
tinyai-compact reply.json --dotted         # nested fields as columns (not for very small models)
tinyai-compact short.txt --decode          # back to JSON
```

```python
from tinyai.compact import decode, encode
text = encode({"done": True, "records": [{"id": 1, "city": "Leeds"}, {"id": 2}]})
```

It refuses input it cannot keep exactly, such as duplicate keys. It measures
length in characters; pass `cost=` a token counter to optimise for one model.
If you will ask a model which fields are **missing**, send indented JSON: a 7B
model was worse at that from the shorter forms (`docs/research.md`, Step 5e).

## Read requests without a language model

`tinyai-read` says what kind of request a text is and pulls out its details. You
train it on your own examples, one JSON object per line, with `null` as the kind
of anything off-topic:

```json
{"text": "weather in Leeds", "kind": "weather", "fields": {"city": "Leeds"}}
{"text": "how old is the moon", "kind": null}
```

```bash
tinyai-read model.json --train examples.jsonl
tinyai-read model.json "weather in Derby"
```

It needs a few hundred examples of each kind to do well. In our test it read a
request in under a millisecond, but refused 2.7% of requests it should have taken,
so send what it refuses somewhere else (`docs/research.md`, Step 7c).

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

See [docs/roadmap.md](docs/roadmap.md) for phase-by-phase progress and [docs/next-steps.md](docs/next-steps.md) for the current priorities.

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
- PPM, context mixing and variable-order Markov models (established adaptive prediction and compression techniques)

Any eventual novelty must come from measured results and architecture, not from terminology.

**Novelty caveat.** Adaptive model selection and mixing are established techniques in statistical language modelling and compression, including PPM (Prediction by Partial Matching), context mixing and variable-order Markov models. TinyAI therefore does not claim novelty for the underlying prediction or mixing algorithms. The research question is whether these established techniques can serve as implementations of a broader **AI runtime abstraction**: a predictor interface that can dynamically select prediction resolution, model complexity and computational cost according to uncertainty and resource constraints. Any novelty claim must ultimately be demonstrated by the resulting abstraction, runtime, interfaces, composition model or empirical properties, not by rediscovering context mixing.

**The project prefers rediscovering known techniques experimentally over pretending they are new.** Established algorithms provide useful baselines and building blocks for testing whether the proposed abstraction is useful. Do not try to make the algorithm novel prematurely; make the abstraction useful.

## Current thesis

> **Build the smallest useful predictive primitive, measure it ruthlessly on CPU, and add complexity only when measurements justify it.**

## Licence

Apache License 2.0. See `LICENSE` and `NOTICE`. The datasets used in the experiments keep their own licences (see `docs/datasets.md`) and are not included in this repository.
