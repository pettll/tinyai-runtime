# Roadmap

## Phase 0
- runtime skeleton
- representations
- deterministic baseline
- tests

## Phase 1
- public benchmark dataset
- unigram and Markov baselines
- character predictor
- byte predictor
- tiny neural predictor
- RAM/latency harness

## Phase 2
- N-gram bit predictor
- neural bit predictor
- entropy and compression measurements
- multi-bit prediction

## Phase 3
- hierarchical semantic/byte/bit prediction
- uncertainty-driven refinement
- adaptive representation selection

## Phase 4
- model serialization
- streaming API
- memory budget enforcement
- optional Rust/C++ backend
- single-file deployment

## Phase 5
Select one real workload:

- local log classification
- CI/CD risk classification
- support routing
- document routing
- offline intent detection

Do not build all of them simultaneously.

## Conceptual layers and phases

The phases build the stack from the bottom (see `docs/concepts.md`). A layer is added only when measurements from the layer below justify it.

| Layer | Phases | Status |
| --- | --- | --- |
| Representation (byte, bit; later character, token, semantic) | 0, 1 | byte and bit built |
| Predictors (baselines, N-gram, tiny neural) | 0, 1, 2 | DecisionModel baseline and N-gram predictor built |
| Universal predictive substrate (shared `P(T | S)` interface) | 1, 2, 3 | hypothesis under test |
| Adaptive resolution (uncertainty-driven refinement) | 3 | tested (Steps 2 and 2b): the gate works, but bit-level escalation and adaptive model selection were both beaten by plain context mixing |
| AI runtime (loading, memory budgets, selection, composition) | 4 | concept only |
| AI syscalls (`predict`, `decide`, `score`, `verify`, `rank`...) | 4, 5 | concept only |
| AI type system (`Prediction[T]`, `Distribution[T]`) | 4, 5 | concept only |
| AI OS | none | out of scope |

