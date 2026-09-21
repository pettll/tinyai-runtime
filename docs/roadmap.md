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
