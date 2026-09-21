---
title: "Treating AI as a computational substrate rather than a model"
slug: "01-ai-as-substrate"
series: "TinyAI research log"
part: 1
date:
experiment_date: 2026-09-21
status: draft
summary: "TinyAI asks whether AI can be a small, model-independent predictive layer, and sets out its vocabulary and status. A hypothesis, not a result."
tags: [tinyai, prediction, framing, abstraction, runtime]
commit: "3b9a4e1"
results_file: "none (conceptual article)"
---

# Treating AI as a computational substrate rather than a model

**Key finding.** There is no finding yet, and this article does not claim one. It states a hypothesis: that useful AI might be built from a few prediction primitives that do not depend on any particular model, much as ordinary software is built from a few primitives that do not depend on any particular processor. Most of the layers described below are ideas, not code, and the article says which.

## Summary

- **Background.** Most AI applications treat a model, usually a large language model driven by a text prompt, as the basic building block.
- **Aims.** To explain what the TinyAI project is exploring and to define its vocabulary, so that later articles can be read without guessing.
- **Methods.** None. This is a framing article with no experiment behind it, and it marks the implementation status of every layer.
- **Results.** None. A short section reports what the first three experiments say so far, which is little.
- **Conclusions.** The idea is testable but unproven. The underlying algorithms are established, and only the abstraction around them is the research question.

## Question

What is TinyAI trying to explore, and what do its terms (predictor, universal predictive substrate, AI syscall, AI type system, AI runtime, AI OS, adaptive resolution) mean? The answer decides how the project's experiments are read: as attempts to build a smaller language model, or as tests of a different abstraction. The project is the second.

## Background

Most AI applications today have this shape:

```text
Application → Prompt → LLM → Text
```

The model is the fundamental abstraction. The application talks to it in text, must parse what comes back, and is tied to whichever model sits at the end.

TinyAI is a CPU-first research prototype built around a different hypothesis: AI can be treated as a computational substrate rather than a model. A model is one implementation of prediction, and a predictor is the abstraction. The project is not primarily an attempt to build a smaller language model. Small, quantised or distilled language models keep the existing paradigm and shrink it, whereas TinyAI asks what happens if the model is not the fundamental abstraction at all.

The analogy is software. Programs are built from a few abstractions: instructions, primitive data types, functions, system calls and operating-system services. The project asks whether useful AI can be expressed as a similarly small set of composable primitives. This is a motivation, not evidence.

**NOTE:** the initial constraint is strict. The first system must run on an ordinary CPU-only machine, with no GPU, less than 12 GB of total system memory, a target of under 2 GB for runtime plus model, and offline operation.

## Approach: the vocabulary

A framing article has no method, so this section defines the terms instead, from the top of the stack to the bottom. Every code fragment is a **design sketch**, not working code. The only related piece that exists is a lexical baseline, `DecisionModel.predict(text, choices)`, which picks among labels by counting word and trigram overlap. It is a deliberately simple reference, not a serious classifier.

**Predictor.** The basic abstraction. It takes a state or context and produces a prediction about a target, written `P(target | state)`. The target need not be text. It could be an intent, a risk, a decision, a byte or a single bit. A useful predictor returns more than one answer (a value, a probability and some measure of confidence). It predicts and does not necessarily act, a distinction the project treats as important.

**Universal predictive substrate.** The hypothesis that different AI tasks are the same operation underneath. Classification, generation, recommendation and forecasting are usually treated as different kinds of problem with different kinds of model. The substrate idea is that they could be interfaces over one common layer:

```text
              Universal Predictive Substrate
                          │
      ┌─────────┬─────────┼─────────┬─────────┐
      ↓         ↓         ↓         ↓         ↓
    Intent     Risk     Token     Byte      Bit
```

The representation changes and the operation does not. Whether this survives real tasks is an open question, not an assumption.

**Representation.** What is predicted, at what granularity. The project treats it as a variable rather than something fixed inside the intelligence layer. The ladder, from coarse to fine, is semantic, decision, label, token, character, byte, bit. The question is not whether bits can replace tokens, which would usually be inefficient, but whether a system can choose the right representation for the prediction it needs.

**AI syscall.** The interface between application and substrate. An operating system exposes stable primitives such as `open` and `read`, and applications do not care how the kernel implements them. The AI equivalent would be a small set of calls (sketched so far: `predict`, `decide`, `score`, `classify`, `rank`, `verify`, `resolve`, `extract`, `route`, `compare`). The application would depend on the contract, not the model:

```text
risk   = ai.predict(transaction, target=Risk)      # design sketch
intent = ai.predict(message,     target=Intent)    # design sketch
```

Behind such a call could sit a lookup table, a decision tree, a Markov model, a small neural network or a local language model.

**AI type system.** AI applications often pass meaningful concepts, such as an intent or a risk, around as unstructured text. The idea is to treat outputs as typed semantic values, so that "probably fraudulent" becomes something like `Risk(Fraud, probability=0.87)`. Uncertainty makes this harder than ordinary typing: a request for a `Risk` would in effect return a distribution over possible risks.

**AI runtime.** The component that executes these primitives locally: loading predictors, choosing representations, managing memory, enforcing types, measuring latency, handling uncertainty and choosing fallbacks. Think of a small execution environment for AI primitives.

**AI OS.** A possible higher layer that would matter only if the runtime began to manage persistent state, identity, permissions, tools and processes. **IMPORTANT:** it is out of scope for the first prototype, and the project should not start by building one.

**Adaptive resolution.** The idea that a runtime need not run its most expensive prediction every time. It predicts cheaply first and refines only when uncertain:

```text
                   Prediction
                       │
            ┌──────────┴──────────┐
       sufficiently sure       uncertain
            │                      │
         return            spend more computation
```

The refinement could be a finer representation or a more complex model. The aim is to avoid spending computation where it is unnecessary, since CPU time and memory are the main constraints.

## The layered stack and what exists

The project starts at the bottom and adds a layer only when measurements from the layers below justify it.

```text
                    APPLICATION
                         │
   ┌─────────────────────┴─────────────────────┐
   │ AI OS                                     │
   │ AI type system                            │
   │ AI syscalls (predict, decide, score, ...) │
   │ AI runtime                                │
   │ Universal predictive substrate            │
   │ Predictors                                │
   │ Representation                            │
   │ CPU / RAM                                 │
   └───────────────────────────────────────────┘
```

| Layer | Status | Detail |
| --- | --- | --- |
| AI OS | out of scope | Not started. |
| AI type system | concept only | No code. |
| AI syscalls | concept only | `DecisionModel.predict` is the only prototype. |
| AI runtime | concept only | No runtime exists. |
| Universal predictive substrate | hypothesis under test | The claim the experiments are meant to test. |
| Predictors | partly built | A lexical decision baseline and a count-based N-gram predictor. |
| Representation | built | Byte and bit. Semantic, token and character do not exist yet. |

## Novelty: what is not new

Adaptive model selection and mixing are established techniques in statistical language modelling and compression, including PPM (Prediction by Partial Matching), context mixing and variable-order Markov models. TinyAI does not claim novelty for the underlying prediction or mixing algorithms. Citations are **PENDING**, because none has been checked for this article.

The research question is whether such techniques can serve as implementations of a broader **AI runtime abstraction**: a predictor interface that chooses prediction resolution, model complexity and computational cost according to uncertainty and resource constraints. Any novelty claim must be demonstrated by the resulting abstraction, runtime, interfaces, composition model or measured properties, not by rediscovering context mixing. The project therefore prefers rediscovering known techniques experimentally to pretending they are new. The test is whether one `predict()` contract can accommodate a PPM-style byte predictor and a semantic intent classifier without the application caring about the algorithm behind it. That question is unanswered.

## Open design question: what is uncertainty?

**PENDING.** In the design sketch a prediction result carries a value, a probability and an `uncertainty` field. As sketched, `uncertainty` is one minus the probability of the chosen answer, which makes it redundant. Before a prediction type is built, the project must decide what uncertainty means. One candidate is the entropy of the whole distribution, which differs from the probability of the top choice, because two distributions can share a top probability and spread the remainder very differently. The project intends to settle this in a later step, using benchmark evidence.

## What the first experiments say so far

These are three small experiments on one corpus, and they say little about the framing above. Both used count-based models on a held-out slice of the enwik8 text corpus (Wikipedia XML), in a single run on a single machine.

**Step 1.** Comparing byte-level with bit-level prediction, the best byte model (four bytes of context) reached 2.5282 bits/byte. The best bit model reached 3.3397 bits/byte and needed 8 sequential prediction steps per byte. A flat bit-level predictor was not the promising direction.

**Step 2.** Adaptive resolution was tested directly: a cheap byte model decided, from its own uncertainty, when to escalate to a bit-level model. The entropy gate worked, meaning the cheap model's uncertainty was a useful signal for when to spend more computation. Escalating to bits did not pay, because a cheaper mixture of two byte models beat every bit-level cascade tried. The evidence supports adaptive resolution within one representation and does not yet support a byte-to-bit ladder.

**Step 2b.** The next experiment kept the representation fixed at bytes and varied the model instead, asking whether a runtime could choose predictive complexity dynamically. The result was negative. Gating beat always escalating to a higher-order model, but simply mixing byte models of orders 2 to 6 with fixed weights reached 2.2746 bits/byte, better than every adaptive variant on both quality and CPU time (the best gate reached 2.4992 bits/byte, and the best context-dependent mixture 2.3411 bits/byte). The entropy signal used as the gate in Step 2 was also expensive: computing it over the full 256-value distribution cost 1.293 CPU seconds per megabyte, compared with 0.077 for a count of how often the context had been seen. That is a rediscovery of ordinary context mixing, not a new result. The mechanism worked (weights that depend on context beat a single set of weights without overfitting), but at this scale the economics failed, because a lookup in a count table is too cheap for a decision about it to pay.

**NOTE:** none of this tests the type system, the syscall interface, the runtime or the substrate hypothesis itself. All three experiments are planned to be written up in later articles.

## Limitations

- This is a framing article. Nothing in it is a measurement, and its main claims are design positions.
- The design sketches are not built. The type system, the syscalls beyond one lexical prototype, and the runtime do not exist.
- The substrate is a hypothesis and may fail on real tasks. The article offers no evidence either way.
- The three experiments cited use one corpus, count-based models only and a single run each.
- The meaning of uncertainty in a prediction result is undecided (PENDING).
- No literature was checked, so all citations are PENDING and the novelty position rests on the project's own reading.

## Conclusion

TinyAI explores whether AI can be treated as a small, model-independent substrate for prediction, with typed outputs, a syscall-like interface and a runtime that spends computation according to uncertainty. That is a hypothesis under test, not a result. Only the lowest layers exist: byte and bit representations and two simple predictors. The algorithms underneath are established, and the project does not claim otherwise. What it wants to learn is whether the abstraction around them is useful.

The next article looks closely at the first experiment: what counting alone extracts from text at byte level compared with bit level.

## Reproducing this

There is no experiment to rerun. The sources are files in the repository.

```text
git checkout 3b9a4e1
docs/concepts.md   conceptual position, vocabulary and layer status
README.md          core concept and MVP scope
docs/research.md   Steps 1, 2 and 2b, the source of the numbers above
```

Commit `3b9a4e1` introduced `docs/concepts.md`. The novelty caveat was added in later commits, so the current repository state is the fullest source for it. Result file: none (conceptual article). The numbers were checked against the text of `docs/research.md` and not rerun.

## Timeline

| Date | Step | Event | Evidence (commit) |
| --- | --- | --- | --- |
| 2026-09-21 | concept | Core concepts and layered framing added (`docs/concepts.md`) | `3b9a4e1` |
| 2026-09-21 | 1 | N-gram bit versus byte benchmark | `9e333dc` |
| 2026-09-21 | 2 | Gated byte-to-bit refinement benchmark | `08ff485`, `7c18956` |
| 2026-09-21 | 2b | Adaptive model-resolution benchmark (negative result) | `4e5a723` |

The work was recorded on 21 September 2026. This article is a draft and has no publication date.

**Previous:** none | **Next:** `02-bits-versus-bytes` | **All:** `docs/timeline.md`
