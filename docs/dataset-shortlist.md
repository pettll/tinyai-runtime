# Dataset shortlist for Step 3a

Status: **approved by the user, 2026-09-22.** Dataset: CLINC150, GitHub distribution, CC BY 3.0 Unported. Nothing has been downloaded, and no adapter or fetch script has been written (that is Step 3b).

Purpose: choose the public dataset for the Step 3 real decision benchmark, which asks
whether the `Predictor` abstraction used for `P(next byte | context)` in Steps 1, 2 and 2b
also carries `P(intent | text)`. The criteria are those in `docs/next-steps.md`, Step 3:
permissive and clearly documented licence, English text, multiple semantic classes, enough
examples for a non-trivial task, train/validation/test splits or enough information to
build disjoint ones, no external API, manageable size, and established use in NLP research.

The dataset is chosen before any benchmark exists, so no candidate has been favoured
because it looked likely to flatter a small CPU predictor. Where that consideration cuts
the other way it is stated explicitly below.

## Verification method

Every licence line in the table below was read from a source fetched on 2026-09-22, not
recalled. The exact URL is given in each row. Where a fetch failed or a source is silent,
the row says so and the candidate is dropped or marked **PENDING** rather than filled in.

Example counts come from the dataset's own README or landing page. **On-disk file sizes
were not measured**, because nothing was downloaded; they are marked **not measured**.

## Candidates

| Dataset | Examples | Classes | Licence (verified source) | Splits | Verification status |
| --- | --- | --- | --- | --- | --- |
| CLINC150 (`clinc/oos-eval`) | 15,000 train / 3,000 val / 4,500 test in-scope, plus 100/100/1,000 out-of-scope (23,700 instances in total) | 150 in-scope intents (+ 1 out-of-scope) | **Depends on the distribution.** GitHub repository: CC BY 3.0 Unported — https://raw.githubusercontent.com/clinc/oos-eval/master/LICENSE . UCI repository (same data, DOI 10.24432/C5MP58): CC BY 4.0 — https://archive.ics.uci.edu/dataset/570/clinc150 . See "Licence discrepancy" below | Official train/val/test in one JSON file | **Verified**, both distributions (both licence sources read). Size on disk **not measured** |
| Banking77 (`PolyAI-LDN/task-specific-datasets`) | 10,003 train / 3,080 test | 77 intents | CC BY 4.0 — https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/LICENSE | Train/test only; **no official validation split** | **Verified** (licence file read; counts from repo README). Size on disk **not measured** |
| MASSIVE (`alexa/massive`) | > 1,000,000 utterances across 52 languages; English subset size **not verified** | 60 intents | Data: CC BY 4.0 — https://raw.githubusercontent.com/alexa/massive/main/NOTICE.md ; repository code: Apache 2.0 — https://raw.githubusercontent.com/alexa/massive/main/LICENSE.txt | Official train/dev/test partitions (inherited from SLURP) | **Verified** for licence; English subset counts **PENDING** |
| SNIPS NLU benchmark (`snipsco/nlu-benchmark`) | "more than 2000 queries" per intent in the full training files; exact per-split counts **not verified** | 7 intents | CC0 1.0 Universal (public domain dedication) — https://raw.githubusercontent.com/snipsco/nlu-benchmark/master/LICENSE | Train and validation JSON files per intent; a held-out test split is **not clearly documented** | **Verified** for licence; split sizes **PENDING** |
| 20 Newsgroups | approx. 18,846 documents (`bydate` version) | 20 newsgroups | **No licence statement found.** The official page — http://qwone.com/~jason/20Newsgroups/ — carries no licence, copyright or terms-of-use text at all (checked the full page text) | `bydate` version gives a date-based 60/40 train/test split | **Dropped**: licence unspecified at source |
| AG's corpus of news articles (AG News) | more than 1,000,000 articles in the source corpus | 4 topic classes in the common derived subset | Non-commercial only, no redistribution, article copyright retained by the news sources — http://groups.di.unipi.it/~gulli//AG_corpus_of_news_articles.html | The widely used 120,000/7,600 subset is a third-party derivation, not from this page | **Dropped**: licence is not permissive |

Candidates considered and **not** verified inside the time box, and therefore not
recommended: SST-2, TREC question classification, DBpedia classes, and the Amazon and Yelp
review category sets. Their licences were not checked against a primary source in this
session, so this document makes no claim about them. If the user wants one of them on the
list, the licence must be fetched first.

## Fit against the criteria

### CLINC150

#### Licence discrepancy (two distributions, two licences)

The same dataset is published in two places under two different Creative Commons versions.
Both were fetched and read on 2026-09-22:

| Distribution | Licence as stated by that source | Source read |
| --- | --- | --- |
| `clinc/oos-eval` GitHub repository (the authors' own) | `LICENSE` file opens "Creative Commons Legal Code / Attribution 3.0 Unported"; a grep of the file for the version string returns only "Attribution 3.0 Unported" | https://raw.githubusercontent.com/clinc/oos-eval/master/LICENSE |
| UCI Machine Learning Repository, dataset 570, DOI 10.24432/C5MP58 | "Creative Commons Attribution 4.0 International (CC BY 4.0) license"; describes the same 23,700 instances and the same `data_full.json` layout | https://archive.ics.uci.edu/dataset/570/clinc150 |

Both statements are recorded because they disagree; neither is silently preferred. Both are
permissive, attribution-only licences, and the practical obligation is the same in each
case (credit the source and the paper). **NOTE**: this document does not claim the two are
legally interchangeable, and it does not claim that the GitHub repository is CC BY 4.0. It
claims only what each source says about the copy it serves.

The consequence for Step 3b is a rule, not a guess: **record the licence of the exact
distribution that is downloaded**, alongside its URL and SHA-256, in `docs/datasets.md`.
Writing "CLINC150 = CC BY 4.0" without naming the distribution would be a claim neither
source supports on its own.

#### Fit

Whichever distribution is used, the licence is permissive: reproduction, adaptation and
redistribution are allowed with attribution. **NOTE**: the GitHub README carries no separate
licence paragraph, so the repository-level `LICENSE` file is the whole statement there; it
covers the data files in `data/`, which is what we would use.

Against the criteria: English; 150 in-scope intent classes, which is by far the most
demanding label space on this list; 22,500 in-scope utterances in an official, already
disjoint and class-balanced 100/20/30-per-class train/validation/test split, so the
validation discipline used in Steps 2 and 2b (validation selects every threshold, test is
touched once) transfers unchanged; distributed as a single JSON file in a public Git
repository, so no API and no account; established in the literature through Larson et al.
(EMNLP-IJCNLP 2019), giving published comparison points. The dataset also ships an
out-of-scope portion, which is a natural test of whether a predictor's uncertainty signal
is meaningful — directly relevant to the gate signals measured in Steps 2 and 2b, though
that portion can be ignored in 3c if it complicates the first baseline.

The honest counterweight: 150 classes with only 100 training utterances each is a hard,
low-resource task for a small lexical or n-gram predictor. This choice is likely to produce
a *less* flattering headline number than a 4-class or 7-class alternative.

### Banking77

CC BY 4.0, read from the repository's `LICENSE` file ("Creative Commons Attribution 4.0
International Public License"), with the README stating that the shared datasets are
licensed under that file. This is the cleanest and most modern licence on the list.

Against the criteria: English; 77 fine-grained banking intents; 10,003 train and 3,080 test
examples; plain files in a public repository, no API; small; well established as an
intent-classification benchmark. The single real gap is that the repository provides
**train and test only**, so a validation split would have to be carved out of the training
set by us. That is doable correctly (stratified, fixed seed, frozen and documented like the
Step 1 split), but it is one more thing to get right and to defend in the write-up, whereas
CLINC150 hands us an official one.

### MASSIVE

The data licence is stated unambiguously in `NOTICE.md`: "The MASSIVE dataset is licensed
under CC BY 4.0, Copyright Amazon.com Inc. or its affiliates", with the underlying SLURP
text also CC BY 4.0. The repository's `LICENSE.txt` is Apache License 2.0, which covers the
code. Both are permissive; the split between code and data licence is documented, not
ambiguous.

Against the criteria: it has official train/dev/test partitions and 60 intents, which fits
well. The drawback is scope. MASSIVE is a 52-language parallel corpus of over one million
utterances, and Step 3 wants English only and a small download. Extracting the English
partition is straightforward in principle, but the English subset size was **not verified**
in this session, and pulling a multilingual archive to use one language conflicts with the
"manageable size, prefers small" criterion. Worth keeping as a second choice if we later
want a larger or multilingual variant of the same task.

### SNIPS NLU benchmark

CC0 1.0 Universal, read from the repository's `LICENSE` file, which opens "CC0 1.0
Universal / Statement of Purpose". This is the most permissive licence on the list: a public
domain dedication, no attribution obligation.

Against the criteria: English; JSON files in a public repository, no API; small; genuinely
established, since the 2017 Snips benchmark is widely cited in intent-classification work.
Two problems. First, only 7 intents, which is a thin semantic label space for a step whose
point is to test whether the abstraction carries a real multi-class semantic target.
Second, the repository is organised as per-intent training files at several training-set
sizes plus validation files; a documented held-out **test** split was **not** confirmed, so
we would be defining our own. Given that 7 classes would also make the task easier, and we
are explicitly not optimising for a flattering number, this is a weaker fit than CLINC150
or Banking77 despite having the best licence.

### 20 Newsgroups (dropped)

The official page at `qwone.com/~jason/20Newsgroups/` was fetched and its full text
searched: it contains **no** licence, copyright or terms-of-use statement of any kind. The
data are widely redistributed (for example by scikit-learn), but wide redistribution is not
a licence, and this project records a licence only when it has read one. Per the
the project's honesty rule this is "unknown", not "probably fine", so the candidate is dropped
rather than marked PENDING. It could be reinstated only if a primary licence source turns
up.

### AG News (dropped)

The source page was fetched over plain HTTP (HTTPS is not served) and states: the corpus is
provided "for research purposes in data mining ... and any other non - commercial
activity"; "You are encouraged to download this corpus for any non-commercial use"; "You
are not authorized to change the corpus or to re-distribute (part of) it with a different
name"; and "The copyrigth of the news articles belongs to the orginal news sources" [sic].

That is a non-commercial, no-derivatives-by-another-name grant over text whose copyright
sits with third parties. It fails "permissive and clearly documented licence" on the first
clause, and the commonly used 120,000/7,600 four-class subset is a third-party derivation
whose relationship to this grant is not documented. Dropped.

## Recommendation

**Use CLINC150**, `data_full.json`. User decision recorded 2026-09-22: CLINC150 is the
Step 3 dataset.

**Distribution to fetch, confirmed by the user 2026-09-22**: the authors' GitHub repository
`clinc/oos-eval` (`data/data_full.json`), licence CC BY 3.0 Unported as stated by that
repository. Its own licence and URL go into `docs/datasets.md` with the SHA-256 taken at
fetch time.

Reasoning, in the order the criteria are weighted for this step:

1. **Licence.** Permissive and verified from the distribution's own licence source, not from
   a summary, in both available distributions. Attribution is the only obligation, and we
   cite the source paper anyway.
2. **Splits.** It is the only shortlisted candidate with an official, class-balanced,
   already disjoint train/validation/test split. Steps 1, 2 and 2b all depend on a frozen
   split where validation chooses every parameter and test is touched once; inheriting that
   structure removes a whole category of methodological risk, and it makes our numbers
   directly comparable with published ones.
3. **Semantic difficulty.** 150 classes is a real semantic target, not a topic proxy. If the
   `Predictor` abstraction only survives on 4 or 7 coarse classes, that is a weak result.
   This choice makes the step harder, not easier, which is the right direction given that
   Step 3 is a test of an abstraction rather than a leaderboard entry.
4. **Cost.** One JSON file from a public Git repository: no API, no account, no
   multi-gigabyte archive. Comfortably inside the project's under-2-GB runtime budget,
   though the exact file size is **not measured** and should be recorded in
   `docs/datasets.md` at fetch time, with its SHA-256.
5. **Bonus, not a reason.** The out-of-scope portion offers a ready-made uncertainty and
   calibration test, which connects to the gate-signal work in Steps 2 and 2b. It is
   optional for 3c and should not drive the choice.

6. **Breadth of the label space.** The user's argument, recorded here: CLINC150's intents
   span several unrelated domains, whereas Banking77 is deliberately single-domain, so a
   classifier there can exploit one coherent vocabulary. A broad intent set is the better
   test of whether the abstraction generalises beyond one semantic domain. **NOTE**: the
   often-quoted figure of 10 domains was **not verified** in this session; only the count of
   150 in-scope intents was read from the source.

**Banking77 as a later cross-domain check, not a co-primary.** User decision recorded
2026-09-22: do not combine the two in Step 3. Run CLINC150 first, then optionally repeat the
benchmark on Banking77 (CC BY 4.0, verified) as a single-domain replication, to test whether
the result holds when the vocabulary is narrow and coherent. That keeps the experimental
story honest — one dataset, one first answer — and gives a clean replication afterwards.

Numbered as **3f** in `docs/next-steps.md`, confirmed by the user 2026-09-22.

If Banking77 were promoted to primary instead, the one gap to close first is the missing
official validation split: it would have to be carved from the training data, stratified,
with a fixed seed, and frozen before any model is fitted.

## Open items before 3b

- [x] **DONE** User approval of the dataset: CLINC150, decided 2026-09-22.
- [x] **DONE** Distribution confirmed by the user: GitHub `clinc/oos-eval`, CC BY 3.0 Unported.
- [ ] **PENDING** Record the chosen dataset in `docs/datasets.md` following the enwik8
      pattern: source URL, description, size in bytes, SHA-256 taken at fetch time, licence
      **of that exact distribution** with the verified source URL, format, storage policy
      (`data/` stays gitignored) and the fetch command.
- [ ] **PENDING** File size on disk, and the exact byte count of the JSON file: **not
      measured**, because nothing has been downloaded.
- [ ] **PENDING** Confirm the attribution wording the chosen licence requires (CC BY 3.0 or
      CC BY 4.0), and where it goes (`docs/datasets.md` and any article that uses the data).
- [ ] **PENDING** If Banking77 is chosen instead, define the stratified validation split
      (seed, proportion) and freeze it before any model is fitted.
