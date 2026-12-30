# Core Concepts

This document states the conceptual position of the project: what TinyAI is trying to explore, the vocabulary it uses, and how the pieces relate. It is a hypothesis, not a description of what is built. The implementation status of each layer is marked explicitly (see section 12).

## The central idea

> **TinyAI is exploring whether AI can be treated as a computational substrate rather than a model.**
>
> A model is one implementation of prediction. A predictor is the abstraction. An AI syscall is the interface. An AI type system defines what is being predicted. A universal predictive substrate provides the common computational layer. A runtime executes it locally. An AI OS could eventually build higher-level state, memory, tools, identity and policy on top of these primitives.
>
> The project starts at the bottom, with tiny CPU-only predictors and bit-level prediction, and works upward. The objective is to discover how far useful intelligence can be pushed towards the smallest possible computational primitive.

TinyAI is not primarily an attempt to build a smaller language model. It asks whether useful AI can be expressed as a small set of composable computational primitives, in the way traditional software is built from a few abstractions: CPU instructions, primitive data types, functions, system calls, operating-system services and programming languages.

Most AI applications today expose the model as the fundamental abstraction:

```text
Application → Prompt → LLM → Text
```

TinyAI explores a different layering:

```text
Application
    ↓
AI abstraction (typed)
    ↓
AI syscall
    ↓
Predictor
    ↓
Predictive substrate
    ↓
Representation
    ↓
CPU
```

The aim is to separate **what an application wants the AI to do** from **how the underlying predictive computation is implemented**. An application should ideally be able to write:

```python
risk   = ai.predict(transaction, target=Risk)
intent = ai.predict(message, target=Intent)
bit    = ai.predict(context, target=Bit)
```

without knowing whether the implementation is a decision tree, a lookup table, a Markov model, a neural network, a compressed model, a probabilistic model, a CPU-optimised model, or something not yet invented. This gives the central research question:

> **Can AI be reduced to a small, model-independent predictive substrate from which useful higher-level intelligence can be constructed?**

NOTE: the code samples in this document are design sketches. Only `DecisionModel.predict(text, choices)`, the byte and bit representations, and the metrics helpers exist today.

## 1. The predictor

The most fundamental abstraction is the **Predictor**. It takes a state or context and produces a prediction about a target.

```python
result = predictor.predict(state=context, target=target)
```

The target does not have to be text. It could be an intent, risk, decision, entity, class, score, token, character, byte, bit, number, event or action. For example:

```text
predict("The customer wants to cancel their order", target=Intent)

Intent:
    cancellation: 0.94
    refund:       0.04
    information:  0.02
```

The same abstraction could in principle perform `predict(context, target=Bit)` and return `P(0) = 0.37`, `P(1) = 0.63`.

### Predictor output

A useful predictor should not return only a single answer. A richer result could look like:

```python
Prediction(
    value="fraud",
    probability=0.87,
    uncertainty=0.13,
    representation="semantic",
    metadata=...,
)
```

This lets applications decide their own confidence thresholds, fallback behaviour, verification or escalation. The predictor does not necessarily **act**. It predicts. That distinction is important.

PENDING (open design question): in the sketch above `uncertainty` is simply `1 - probability`, which is redundant. Before a `Prediction` type is added it must be decided what uncertainty means (for example, the entropy of the whole distribution, which differs from the probability of the top choice). This will be settled in Step 4 of `docs/next-steps.md` (Step 2 produces the first evidence on uncertainty-based gating), with evidence from the benchmarks.

## 2. The universal predictive substrate

The **universal predictive substrate** is the layer underneath the predictor. The hypothesis is that different AI tasks can be seen as the same operation:

```text
Given state S, predict target T:    P(T | S)
```

where `S` is the current state or context, `T` is the target representation and `P` is the predictive mechanism.

AI systems today often treat tasks as different in kind:

```text
classification    → classifier
generation        → language model
recommendation    → recommender
forecasting       → time-series model
anomaly detection → anomaly model
embedding         → embedding model
```

TinyAI asks whether these could be interfaces over a common substrate:

```text
                Universal Predictive Substrate
                           │
       ┌───────────┬───────┼────────┬───────────┐
       ↓           ↓       ↓        ↓           ↓
     Intent      Risk    Token    Byte         Bit
```

The representation changes. The fundamental operation does not. Whether this unification survives contact with real tasks is an open question, not an assumption.

## 3. Representation is a variable

Representation must not be hard-coded into the intelligence layer. Modern language models generally operate around tokens. TinyAI treats tokens as one possible representation. The representation ladder is:

```text
Semantic → Decision → Label → Token → Character → Byte → Bit
```

This is not necessarily a strict hierarchy. Other representations could include numbers, vectors, timestamps, events, graph nodes, database records, sensor values, audio samples, image patches, actions and API calls.

The research question is not "can bits replace tokens?", which would usually be inefficient. The more interesting question is:

> **Can an AI system dynamically choose the appropriate representation and resolution for the prediction it needs to make?**

## 4. Hierarchical and adaptive prediction

Instead of forcing every problem through the same representation, a runtime could select the resolution. It makes a coarse prediction first and refines only when needed:

```text
                    Prediction
                        │
             ┌──────────┴──────────┐
        sufficiently sure       uncertain
             │                     │
          return           refine representation
                                   │
                   token → character → byte → bit
```

For example:

```text
Intent = refund, confidence = 0.91   → stop

Intent = refund, confidence = 0.54   → inspect more context
                                     → token-level prediction
                                     → byte-level verification
                                     → final decision
```

NOTE (evidence so far): Step 1 (`docs/research.md`) found that count-based bit models lose to byte models per byte, per megabyte and per second on held-out enwik8 text, and that knowing the bit position within the byte is worth more than four bits of history. That result argues against a flat bit predictor. The hierarchical idea itself was then tested in Step 2. Result: an entropy gate on a cheap byte model is a usable signal for deciding when to spend more computation (gated refinement matched always refining while refining 29.5 per cent of bytes, at 3.36 instead of 9 sequential steps per byte, and beat it when tuned; a later experiment showed this entropy signal is expensive within one representation), but escalating to bit-level prediction was the wrong target on this corpus, because a cheaper byte-order mixture beat every bit cascade. So the evidence supports adaptive resolution within one representation and does not yet support the byte-to-bit ladder. One corpus, count-based models only; see `docs/research.md`.

Step 2b then varied model complexity within bytes. Result (negative): gating beat always-escalating, but plain context mixing of orders 2 to 6 beat every adaptive variant on both quality and CPU, because a count-table lookup is too cheap for a decision about it to pay. The mechanism works (context-dependent weights beat one global weight with no generalisation gap), but at this scale the economics fail. Adaptivity should pay when a component is expensive relative to the decision, which is a testable prediction for later predictors. Step 2b also produced the first evidence for what a predictor interface must expose (a cheap support signal separate from the prediction, a free coverage query, a cost estimate, composition by mixing as well as selection); see `docs/research.md`.

The goal is to avoid spending computation where it is unnecessary. This matters because CPU and memory are the primary constraints. The experiment that would test this is in `docs/research.md` (always-bit, always-byte, hierarchical byte to bit).

## 5. The AI type system

Traditional languages operate on `int`, `float`, `string`, `boolean`, arrays and objects. AI applications often operate on semantically meaningful concepts that are represented as unstructured strings. `"probably fraudulent"` is fundamentally different from `Risk(Fraud, probability=0.87)`.

TinyAI explores treating AI outputs as **typed semantic values** such as `Intent`, `Risk`, `Entity`, `Decision`, `Transaction`, `Address` or `Action`. An application would request:

```python
intent: Intent = ai.predict(message)
```

instead of `llm("Classify the following message...")`. The type describes what the application expects.

### Probabilistic types

AI adds a problem that ordinary type systems do not have: **uncertainty**. A normal program produces `risk: Risk`. An AI system produces something closer to `Distribution[Risk]`:

```text
Risk
├── legitimate: 0.81
├── suspicious: 0.14
└── fraudulent: 0.05
```

This suggests an AI-native type vocabulary: `Prediction[T]`, `Distribution[T]`, `Confidence[T]`, `Uncertain[T]`, `Verified[T]`. Types could also carry constraints:

```text
Risk         probability in [0, 1]
Decision     must have a finite set of choices
Transaction  must contain an amount, a currency and a timestamp
```

This moves AI applications away from treating model output as arbitrary text.

## 6. AI syscalls

The **AI syscall** is the interface between applications and the predictive substrate. Operating systems expose stable primitives (`open`, `read`, `write`, `fork`, `exec`, `mmap`) and applications do not need to know how the kernel implements them. TinyAI explores an equivalent for AI.

Candidate syscalls (none beyond `predict` exist yet):

```text
predict()  decide()  score()  classify()  rank()
verify()   resolve() extract() route()    compare()
```

```python
ai.predict(context, target=Intent)
ai.score(transaction, target=Risk)
ai.verify(document, against=Schema)
ai.rank(products, according_to=Preference)
```

The application depends on the **contract**, not the model:

```text
Application → AI syscall → Predictive runtime → Model / algorithm
```

### Why this matters

Today an application often couples itself to a particular model (a hosted API, a specific local LLM, a specific classifier). With a syscall layer the runtime could choose an implementation according to accuracy requirement, memory limit, latency requirement, CPU availability, model availability, energy budget or privacy requirement:

```text
predict(Intent)
     ├── tiny lookup model
     ├── decision tree
     ├── Markov model
     ├── small neural model
     └── local LLM
```

## 7. The AI runtime

The **AI runtime** executes these primitives. It could be responsible for loading predictors, selecting representations, managing memory, scheduling predictions, caching state, enforcing type constraints, selecting CPU-optimised implementations, measuring latency and memory, handling uncertainty, selecting fallback predictors and composing multiple predictors. It is analogous to a small execution environment for AI primitives.

## 8. The AI OS

The **AI OS** is a possible higher layer above the runtime. It becomes interesting only when the runtime starts managing persistent state, identity, permissions, tools, memory and processes: processes, memory, identity, permissions, events, scheduling, tools, files, network access, policies, transactions and state.

**IMPORTANT:** the AI OS is not the MVP and is explicitly out of scope. TinyAI should not start by attempting to build one. The project first determines whether the lower-level primitives are useful.

## 9. From syscalls to applications

If these abstractions work, an application might look like:

```python
transaction = ai.extract(document, target=Transaction)
risk = ai.predict(transaction, target=Risk)

if risk.confidence < 0.8:
    risk = ai.verify(transaction, target=Risk)

decision = ai.decide(risk, choices=["approve", "review", "reject"])
```

The application does not construct prompts. It expresses what information it has, what type it wants and what decision it needs. This is closer to programming with semantic primitives than with prompts.

## 10. The bit-level experiment

The bit experiment tests the hypothesis at the lowest digital representation. Where a token model predicts token after token, TinyAI asks about `P(bitₙ | bit₁ ... bitₙ₋₁)`. The first experiment uses N-gram (Markov) models with `P(bitₙ | previous N bits)` for N = 0, 1, 2, 4, 8, 16.

The important measurement is not accuracy alone. Each run reports cross entropy (bits per bit and bits per byte), accuracy, prediction latency, total latency, RAM, model size, CPU utilisation and the number of sequential prediction steps. A representation can have excellent predictive efficiency and still need too many sequential operations to be useful.

### Prediction as compression

If a system predicts the next piece of information accurately, it needs fewer bits to describe the outcome. `P(next bit = 1) = 0.99` means the bit carries little uncertainty. `P = 0.50` means it is essentially unpredictable. This suggests, as a research direction only:

> Can useful intelligence be understood partly as efficient prediction of information at the appropriate representation level?

This does not claim that compression and intelligence are identical. It means prediction gives a measurable computational substrate that can be studied independently of large language models.

## 11. Why not just build a tiny LLM?

Tiny, small, quantised, distilled and CPU-run LLMs keep the existing paradigm (language model, then a smaller model, then quantisation, then CPU). TinyAI asks what happens if the model is not the fundamental abstraction: a predictive primitive, then a representation, then specialised computation. A useful result may be a system that does not resemble an LLM internally at all.

### Relationship to quantisation

Quantisation asks how to represent model parameters with fewer bits (FP32, FP16, INT8, INT4, 1-bit or ternary). TinyAI's bit-prediction question is different: can the prediction itself operate at a lower information resolution? The two could be combined (low-bit weights, adaptive representation and CPU execution), but that must be measured rather than assumed. See the distinction in `AGENTS.md`.

## 12. The complete conceptual stack, with status

```text
                            APPLICATION
                                 │
        ┌────────────────────────┴───────────────────────┐
        │ AI OS                                          │  not started, out of scope
        ├────────────────────────────────────────────────┤
        │ AI type system                                 │  concept only
        ├────────────────────────────────────────────────┤
        │ AI syscalls  predict decide score verify rank  │  concept only
        │              (DecisionModel.predict is the     │
        │               only prototype)                  │
        ├────────────────────────────────────────────────┤
        │ AI runtime                                     │  concept only
        ├────────────────────────────────────────────────┤
        │ Universal predictive substrate                 │  hypothesis under test
        ├────────────────────────────────────────────────┤
        │ Predictors: DecisionModel (lexical baseline),  │  partly built
        │             N-gram predictor (Step 1)          │
        ├────────────────────────────────────────────────┤
        │ Representation: byte, bit                      │  built
        │ (semantic, token, character: not yet)          │
        ├────────────────────────────────────────────────┤
        │ CPU / RAM                                      │
        └────────────────────────────────────────────────┘
```

The MVP deliberately implements only the bottom few layers. This keeps the project experimentally grounded instead of trying to build the whole vision at once. Each layer above is added only when measurements from the layers below justify it.

## 13. Research position

TinyAI does not claim these abstractions are already novel inventions. Existing work overlaps with the pieces:

```text
Small / quantised models  → efficient local inference
BitNet                    → low-bit neural network parameters
llama.cpp                 → CPU and local LLM runtime
Probabilistic programming → computation involving uncertainty
AIOS                      → operating-system concepts for AI agents
Semantic Router, System Zero → small, fast decisions in front of large models
Compression research      → prediction as information reduction
PPM, context mixing,
variable-order Markov     → adaptive model selection and mixing
Decision models           → constrained prediction and classification
```

The potential contribution is the combination and abstraction: predictor, AI type system, AI syscalls, universal predictive substrate, adaptive representation and a CPU-first runtime. Whether that is a useful new abstraction is an experimental question.

**Novelty caveat.** Adaptive model selection and mixing are established techniques in statistical language modelling and compression, including PPM (Prediction by Partial Matching), context mixing and variable-order Markov models. TinyAI therefore does not claim novelty for the underlying prediction or mixing algorithms. The research question is whether these established techniques can serve as implementations of a broader **AI runtime abstraction**: a predictor interface that can dynamically select prediction resolution, model complexity and computational cost according to uncertainty and resource constraints. Any novelty claim must ultimately be demonstrated by the resulting abstraction, runtime, interfaces, composition model or empirical properties, not by rediscovering context mixing.

**The project prefers rediscovering known techniques experimentally over pretending they are new.** Established algorithms provide useful baselines and building blocks for testing whether the proposed abstraction is useful. Do not try to make the algorithm novel prematurely; make the abstraction useful.

In practice: known technique (PPM, context mixing, variable-order prediction) sits underneath a TinyAI predictor API, and a resource-aware runtime chooses between a cheap and an expensive predictor. The test of the idea is whether one `predict()` contract can accommodate a PPM-style byte predictor, a semantic intent classifier and later predictors without the application caring about the algorithm behind it.

The experiments so far suggest two adaptive axes, which could eventually both be runtime decisions: what to predict (representation) and how precisely (model complexity). It has to be shown through measurable performance, useful APIs, memory constraints, CPU performance, composability, reproducibility and comparison against existing approaches.

## 14. The research thesis

> **Useful AI may not require a large generative model at every layer. A small set of composable predictive primitives, operating through a common predictive substrate and selecting the appropriate representation for each task, may provide useful intelligence at dramatically lower computational cost.**

The key variables are representation, prediction mechanism, memory, latency, accuracy, uncertainty and composability. The project asks whether AI can be made smaller, cheaper, faster, more deterministic, more composable, more inspectable, more local and more CPU-friendly, without simply shrinking an existing LLM.

## 15. The practical goal and the MVP

The first system must run on an ordinary CPU-only machine: no GPU, less than 12 GB total system memory, a target of under 2 GB for runtime plus model, offline operation, small dependencies and predictable latency. The first milestone is not AGI. It is showing that useful predictive computation can be implemented with very small resources.

The progression, each step justified by measurements from the previous one:

```text
Tiny deterministic predictor → tiny probabilistic predictor
→ bit predictor → byte predictor → character predictor → semantic predictor
→ composable predictors → AI syscalls → AI type system
→ universal predictive runtime → potential AI OS
```

MVP components: `DecisionModel`, `BitRepresentation`, `ByteRepresentation`, prediction metrics, the N-gram bit and byte predictor, and the benchmark harness. The MVP should answer:

1. Can a tiny predictive primitive provide useful decisions?
2. How much information can be predicted at the bit level?
3. What is the CPU cost?
4. What is the memory cost?
5. How does prediction quality change with context size?
6. When does a lower-level representation become computationally impractical?
7. Can different representations share a common predictor interface?

## 16. Long-term vision

A small local intelligence runtime. Instead of `Application → huge model → prompt → text → parse result`, the goal is closer to:

```text
Application → typed AI primitive → AI syscall → predictive runtime
            → appropriate predictor → CPU
```

Eventually `risk = ai.predict(transaction, Risk)` could be as ordinary to a developer as `x = database.query(...)`. The AI system becomes infrastructure rather than a giant model attached to an application.
