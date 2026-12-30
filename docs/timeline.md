# Timeline

Explicit, append-only chronology of the project. Pattern and rules: `docs/protocol.md`.

Dates are ISO 8601. Times are commit timestamps (UTC+01:00) and are evidence of when work was recorded, not of when each experiment ran. Corrections are new rows, never rewrites.

## Events

| Date | Time | Step | Event | Evidence (commit) | Article |
| --- | --- | --- | --- | --- | --- |
| 2026-09-21 | 19:25 | 0 | Phase 0 skeleton committed and published to a private repository | `15f4d0a` | none |
| 2026-09-21 | 19:29 | 0 | Housekeeping: numpy moved to an optional extra, `python -m tinyai` fixed, validation tests added, README example corrected, enwik8 fetch script and dataset record added | `6b58cf6` | none |
| 2026-09-21 | 19:43 | 1 | Held-out N-gram bit versus byte benchmark and resource metrics. Result: byte N=4 reached 2.5282 bits/byte, best bit model 3.3397 bits/byte at 8 sequential steps per byte | `79abaa7` | `02` (proposed) |
| 2026-09-21 | 19:43 | concept | Core concepts and layered framing (`docs/concepts.md`) | `2217c7b` | `01` (proposed) |
| 2026-09-21 | 19:50 | 2 | Step 2 defined: adaptive byte-to-bit refinement | `be4b5e0` | none |
| 2026-09-21 | 20:04 | 2 | Gated byte-to-bit refinement benchmark and results. Result: gate works, bit level was the wrong escalation target (byte N=4/N=3 mixture 2.4138 bits/byte at one step) | `6dd20fe`, `045912c` | `03` (proposed) |
| 2026-09-21 | 20:10 | 2b | Step 2b defined: adaptive predictive model resolution. Delegation rules tightened | `431e414` | none |
| 2026-09-21 | 20:13 | 2b | Novelty caveat added: adaptive mixing is established (PPM, context mixing, variable-order Markov models) | `e1198af` | none |
| 2026-09-21 | 20:17 | tooling | This timeline and `docs/articles/` | `5cc80d3` | none |
| 2026-09-21 | 20:21 | 2b | Adaptive model-resolution benchmark and results. Result (negative): gating beats always-escalating, but plain N=2..6 context mixing (2.2746 bits/byte) dominates every adaptive variant on both quality and CPU. Reproduced identically in three runs (non-timing values) | `83697ab` | `04` (proposed) |
| 2026-09-21 | 20:21 | 2 | CORRECTION to the Step 2 row of 20:04 (`045912c`): Step 2's CPU s/MB figures for the byte model came from a dense 256-value path (0.446 s/MB). Step 2b measured a per-symbol path at 0.069 s/MB (6.4 times cheaper). Step 2's bits/byte results and conclusions are unchanged, and its finding that the gate signal costs more than the prediction is sharpened, but its byte-model CPU figure overstated the cost of a byte prediction | `83697ab` | `03` (note in limitations) |
| 2026-09-21 | 20:28 | articles | Articles 01 to 03 drafted from the notebook; numbers mechanically checked; review corrected an overstated "30 per cent of the sequential work" claim (29.5 per cent of bytes, 3.36 of 9 steps) and provenance commits | `0f5b0d7` | `01`, `02`, `03` (draft) |
| 2026-09-22 | | 3a | Step 3 dataset shortlist and licence verification; CLINC150 approved (GitHub distribution, CC BY 3.0 Unported, verified against a licence discrepancy with the UCI mirror); Banking77 deferred to step 3f | `a498374` | none |
| 2026-09-22 | | 3b | CLINC150 fetch script and canonical dataset adapter (`tinyai.datasets`: `IntentExample`, `ClincSplits`, `load_clinc150`), tests using synthetic fixtures | `85d8991` | none |
| 2026-09-22 | | 3c | First semantic predictor family (`BagOfWordsNaiveBayes`), reusing `DecisionResult`. Test accuracy 0.8751, macro-F1 0.8742 on CLINC150 against a 0.0067 baseline. Independently reproduced (131 non-timing values exact). Explicitly partial: no claim of abstraction generalisation until step 3d exists | `24fc8bf` | `05` (source now exists, not yet drafted) |
| 2026-09-22 | | 3d | Second predictor family (`BagOfWordsSoftmaxRegression`, gradient-descent logistic regression), added to the existing driver with a one-import, one-entry diff. Test accuracy 0.8896, macro-F1 0.8893, juxtaposed with 3c but not compared. Interface held; two honest qualifications recorded (wider than fit/predict, no training-diagnostics slot). Non-convergence at the selected L2 stated plainly. Comparison deferred to 3e | `12386d1` | `05` (source now exists, not yet drafted) |
| 2026-09-22 | | 3e | Step 3 closed: convergence check showed 3d's locked configuration had not converged (0.8896 to 0.9056 accuracy at 10x the iteration cap, still not converged); abstraction validity ("yes, with stated scope") kept strictly separate from predictor quality; interface strain sorted into three tiers, only training diagnostics genuinely strained; published CLINC150 figures (Larson et al. 2019, verified) recorded as context only; five recommendations given for step 4 | `ea4bac3` | `05` (source now exists, not yet drafted) |
| 2026-12-22 | | 5 | Input normalisation benchmark. Spelling repair saved 2.5 to 8.6 per cent of tokens on noisy queries; grammar polishing cost 10.4 per cent more; base64 about four times; TSV saved 59.5 per cent against indented JSON. The corrector also damaged correct unseen words, which intent accuracy did not reveal | uncommitted; `results/normalisation_benchmark-20261223T012256Z.json` | none |
| 2026-12-22 | | 5b, 5c | Safe corrector (clean-text changes cut from 0.73% to 0.12% of words) and lossless compactor (36% to 64% fewer tokens than indented JSON). Step 5 sources are in `94e06e4`, `e4aecff`, `b3a4884`. CORRECTION to the Step 5 Rattle note: the repository has now been read | `results/safe_normalisation_benchmark-20261223T014232Z.json` | none |
| 2026-12-23 | | 5d | Comprehension test on Qwen2.5 1.5B and 7B. Overall accuracy did not differ detectably between formats; the 7B model was worse from the table at saying whether a field was present | `results/comprehension_benchmark-20261223T021407Z.json`, `results/comprehension_benchmark-20261223T031701Z.json` | none |
| 2026-12-23 | | 5e, 6 | Pre-registered repeat of 5d on new records: the table was not detectably worse than compact JSON, writing 'none' did not help the 7B model, and the gap to indented JSON appeared again. `tinyai-compact` command added | `159c6be`; `results/missing_benchmark-20261223T132227Z.json`, `results/missing_benchmark-20261223T140203Z.json` | none |
| 2026-12-23 | | 6b | Dotted columns for nested fields: about level with TOON in size on uniform records and much shorter on records with gaps. The 7B model read nested values as well as from compact JSON but missed optional fields that were present, so the option is off by default. Related-work survey added | `b3057dc`; `results/nested_benchmark-20261223T185451Z.json`, `results/nested_benchmark-20261223T200431Z.json` | none |
| 2026-12-23 | | 7 | Field extraction by position against JSON written by a language model. The open span model GLiNER2 was 7.6 points behind Qwen2.5 7B and did not meet the rule. A perceptron tagger trained on labels scored F1 0.956 | `679c04f`; `results/extract_benchmark-*-20261223T*.json`, `results/tagger_curve-20261223T224958Z.json` | none |
| 2026-12-23 | | 7b | Ten labelled examples in the prompt raised Qwen2.5 7B from F1 0.777 to 0.895, still 6.1 points behind the tagger trained on all labels. Corrects the number of labels the tagger needs: 200 to 500 per kind | `6041e77`; `results/fewshot_benchmark-*-20261224T001720Z.json` | none |
| 2026-12-23 | | 7c | First composition of two predictors: `tinyai.reader` picks the kind of request and marks its fields. Two of the three parts of the rule were met; it refused 2.7% of real requests against a limit of 2% | `6028073`; `results/pipeline_benchmark-*-20261224T*.json` | none |
| 2026-12-23 | | 7e | Negative result: passing the least sure 20% of requests to Qwen2.5 7B lowered F1 from 0.929 to 0.916. The reader found its own weak spots, but the larger model did worse on them | `15c4ad2`; `results/handover_benchmark-20261224T021113Z.json` | none |
| 2026-12-25 | | 7d | Receipts with several items: the tagger (F1 0.912) beat Qwen2.5 7B (0.839) and GLiNER2 (0.678). Keeping fields with the right item cost about 1 point; most of the 7B deficit was tidied counts | `bdfa879`; `results/receipts_benchmark-*-20261225T*.json` | none |
| 2026-12-26 | | 7f | A stricter prompt for Qwen2.5 7B on the receipts: 0.842 against 0.839. Fewer tidied counts, more extra items; the tagger stays 7 points ahead | `521ce9a`; `results/receipts_benchmark-qwen2.5-7b-instruct-q4_k_m-00001-of-00002-20261226T122221Z.json` | none |
| 2026-12-27 | | 8 | One small network on the same text as bytes, bits and base64: 2.226, 2.578 and 2.640 bits per byte. Bytes stay the unit; the rule is not met for bits or base64 | `cf074cd`; `results/neural_repr/summary.json` | none (could extend 02) |
| 2026-12-28 | | 9 | The byte network on the M3's Neural Engine through Core ML: never faster than Core ML on the CPU at float16; energy reading inconclusive. No NPU path | `6cc07c0`; `results/npu/npu_benchmark-20261228T124553Z.json` | none |
| 2026-12-28 | | 10 | Which confidence signal predicts mistakes: 1 minus the top probability, as good as or better than entropy and margin; joining reader stages bought nothing | `2dff123`; `results/uncertainty_benchmark-20261228T142147Z.json` | none |
| 2026-12-28 | | 7d | CORRECTION to Step 7d: the test receipts have 1 to 11 items, not 1 to 22, and the gap with counts compared by digits is +0.031 (-0.001 to +0.068), not +0.030. The planned comparison was reproduced exactly from the saved answers. | `docs/research.md` (Step 7d, Correction) | none |
| 2026-12-29 | | 7 to 7f | Technical report published on Zenodo with the raw results and a copy of the code at `0f4427d` | <https://doi.org/10.5281/zenodo.25730443> | none |
| 2026-12-29 | | 11 | Negative result: a tagger trained on labels written by Qwen2.5 7B scored F1 0.843, 7.5 points behind the same requests with human labels, against a limit of 5. The labels are worth about 133 human labels per kind | `b87d758`; `results/distillation_benchmark-20261229T222930Z.json` | none |
| 2026-12-29 | | 14 | System Zero 0.11.0 against our naive Bayes classifier on CLINC150 with out-of-scope requests: 0.823 against 0.792 macro-F1, rule not met. With the same training data ours was 2.4 points ahead. Its confidence was no better, so the definition of Step 10 stays | `3f62ab3`; `results/system-zero-score-20261230T015642Z.json` | none |

## Articles

Status is one of `PROPOSED`, `DRAFT`, `READY`, `PUBLISHED`. Publication date stays empty until the article is published.

| Part | Slug | Working title | Source | Status | Experiment date | Publication date |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | `01-ai-as-substrate` | Treating AI as a computational substrate rather than a model | `docs/concepts.md` | DRAFT | 2026-09-21 | |
| 02 | `02-bits-versus-bytes` | Bits versus bytes: what counting extracts from text | `docs/research.md` (Step 1) | DRAFT | 2026-09-21 | |
| 03 | `03-gating-byte-to-bit` | When should a predictor spend more computation? Gating byte-to-bit refinement | `docs/research.md` (Step 2) | DRAFT | 2026-09-21 | |
| 04 | `04-adaptive-model-resolution` | Choosing predictive complexity at run time (Step 2b) | `docs/research.md` (Step 2b) | PROPOSED | 2026-09-21 | |
| 05 | `05-semantic-decisions` | Can the same abstraction make useful semantic decisions? (Step 3) | not yet written | PROPOSED, experiment not yet run | | |

**NOTE:** articles 01 to 03 are drafts (numbers checked mechanically against the notebook, interpretation reviewed, not yet proofread for publication). Article 04 is proposed. The titles are working titles.
