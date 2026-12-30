# Related work: small, fast decisions in front of a large model

Search date: 2026-12-29. Sources were read as web pages and abstracts, not in
full, and nothing was installed or run. All figures below are the authors' own.

## Closest: Semantic Router Labs

The lab (<https://semantic-router.org/>) comes from the team behind vLLM Semantic
Router. Its framing is close to this project's: a fast "System One" reads every
request, and a large "System Two" is used only where it is needed.

| Work | What it does | Overlap here |
| --- | --- | --- |
| vLLM Semantic Router (arXiv 2603.04444) | combines thirteen kinds of signal, from rules to neural classifiers, to choose a model for each request | the idea of small predictors in front of large ones |
| System Zero 0.11.0 (<https://system-zero.semantic-router.org/>) | counted rules, naive Bayes and hand-written modules in pure Python; about 0.3 ms per decision on one CPU core; can pass unsure cases to another model | Steps 3, 7c and 7e |
| Decision 3.0 and Vela 3.0 | neural decision models; Vela also marks spans; the smallest model seen in the list has about 150 million parameters | Steps 3 and 7 |
| Prompt compression for the router (arXiv 2603.12646) | shortens inputs to about 512 tokens without a neural model (TextRank, position, TF-IDF, novelty) | Step 13 |

## What this means for the project

- Small predictors in front of a large model, and passing on the unsure cases,
  are not contributions of this project. Do not present them as such.
- System Zero answers with an option, yes or no, or a score. On the pages read it
  does not copy field values out of a text, which is what the span tagger does
  (Step 7: 166,568 weights).
- Step 7e is relevant to a question the lab lists as open, how sure the fast model
  must be before it answers alone: there, the larger model did worse than the
  small one on the requests the small one was unsure of.
- No comparison of bytes, bits and base64 was seen on the lab's site. That is not
  proof that none exists.

## Not comparable yet

System Zero reports 82.1 on CLINC150. The naive Bayes classifier of Step 3c has
a test accuracy of 0.8751 there. The task format, scoring and training data may
differ, so the two numbers must not be set against each other. Step 14 in
`next-steps.md` plans a direct comparison.
