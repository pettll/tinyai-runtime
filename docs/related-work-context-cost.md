# Related work: reducing what a language model is charged for

Search date: 2026-12-23. Written for Step 6b. Sources were read as web pages or
abstracts, not reproduced here. Vendor figures are the vendors' own.

## Kinds of saving

| Kind | What it removes | Examples |
| --- | --- | --- |
| Do not send it again | context repeated on every call | prompt caching, memory layers |
| Send less of it | content judged unimportant (lossy) | LLMLingua-2, The Token Company |
| Send it in a shorter notation | punctuation and repeated names (lossless) | TOON, TRON, `tinyai.compact` |

This project has so far worked only on the third. The savings can add up, but cached input
is already discounted by providers, so a shorter notation is worth less on a
part of the prompt that is served from cache.

## Closest: TOON

TOON is a public, lossless notation for JSON data with tables for uniform lists.
Its version 4 (2026-07-22) added nested columns, `orders[2]{id,customer{name}}`,
and removed the option that wrote nested names with dots. The page read does not
give the reason for the removal.
<https://json2toon.co/blog/toon-v4-whats-new>

Two differences matter here. TOON uses nested columns only when every record has
the same nested keys, and otherwise falls back to an indented list. The table in
`tinyai.compact` keeps its columns and leaves a gap. This was confirmed by
running `@toon-format/toon` 4.4.0. So the idea in Step 6b is not new; the
handling of gaps is the part to measure.

## Independent evidence

- "Notation Matters" (arXiv 2605.29676) tested TOON and TRON in agent benchmarks
  on five open-weight configurations. With only the input shortened, TOON saved
  2 to 18 per cent of tokens and lost 1 to 9 points of accuracy. Asking models to
  write the short notation was worse: some runs used more tokens than JSON.
  This is a warning for `tinyai.compact` too: retrieval questions, as used in
  Steps 5d to 6b, are easier than agent work.
- A pre-registered trial (arXiv 2603.23525) found that a much shorter input can
  come with a longer output, which costs more per token. Its aggressive arm cut
  input by about 60 per cent and total cost did not fall. Only 358 of 1,199 calls
  succeeded, so it is weak evidence. Output length has not been measured in this
  project.

## Landmark: do not generate what is already in the source

The user recalled a post by Ashton Kutcher about ending a tax on tokens. It is
his reply of 2026-12-17 to the launch of Landmark by Landbase, a company his
former firm Sound Ventures invested in. He called the cost of having a model copy
out text the "retyping tax". <https://x.com/danielsaks/status/2133608173156302888>

Landmark extracts records from a document by returning positions in the source
and generates no text. Landbase states a price of 0.042 US dollars per million
input tokens, output free, and claims about 50 times the speed of a general
model. These are the company's figures. One review found no independent
benchmark, no open weights and no published test size that it could read.
<https://explainx.ai/blog/landbase-landmark-1-structured-extraction-50x-faster-190x-cheaper-claimed-vs-verified-december-2026>

This is a fourth kind of saving: it removes output, which usually costs more per
token than input. It is close to this project's founding question, a small
primitive (`extract`) that predicts where an answer is instead of writing it. The
approach is older than Landmark: GLiNER2 is an open model of 205 million
parameters that scores spans against a schema and is described as running on a
CPU. <https://github.com/delyan-boychev/GLiNER2>

## What follows for this project

1. Compare against TOON, not only against JSON (done in Step 6b).
2. Measure output tokens as well as input tokens.
3. Test on a multi-step task, not only on finding a value.
4. Keep model output in JSON.
5. Test an `extract` primitive: an open span model on a CPU against a local
   language model that writes JSON, on accuracy, time and output tokens.
