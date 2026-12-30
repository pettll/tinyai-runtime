# Datasets

This document describes the datasets used for the bit/byte prediction benchmark.

## enwik8

**Source:** http://mattmahoney.net/dc/enwik8.zip

**Description:** enwik8 is the first 100,000,000 bytes of English Wikipedia XML dump, sourced from Matt Mahoney's Large Text Compression Benchmark.

**Size:** 100,000,000 bytes (exactly)

**SHA-256:** `2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8`

**Checksum provenance:** the SHA-256 was recorded from the first download (trust on first use). The source is served over plain HTTP, so the checksum is the integrity check. PENDING: cross-check against an independently published value.

**Second copy (2026-12-27):** for step 8 the cloud workspace could not reach mattmahoney.net, so the corpus was taken from `data/enwik8.gz` in the public GitHub repository `pszemraj/megalodon-enwik8` (shallow clone of its default branch). Decompressed, it is 100,000,000 bytes with the same SHA-256 as the first download. A second host serving the same bytes makes a corrupted first download unlikely, but it is not an independently published checksum, so the PENDING item stays open.

**Licence:** Wikipedia text is published under CC BY-SA 3.0 and GFDL licences (Wikipedia's dual-licensing scheme). The XML markup and Wikipedia's specific formatting are included in the dump.

**Format:** XML with Wikipedia markup. This is not clean prose but rather the raw XML export format, including tags, references, and metadata. When interpreting results, note that the corpus contains substantial non-text markup.

**Storage:** The corpus is **never committed** to the repository. The `data/` directory is listed in `.gitignore`.

**How to obtain:** Run the following command from the project root:

```bash
python scripts/fetch_corpus.py
```

This script will:
- Download enwik8.zip from the source URL
- Extract the corpus to `data/enwik8`
- Verify the file size and SHA-256 hash
- Skip the download if the file already exists and is valid

To force re-download even if the file exists:

```bash
python scripts/fetch_corpus.py --force
```

## CLINC150

**Source:** https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json

**Description:** CLINC150 is an intent classification dataset covering 150 in-scope intents across several unrelated domains, plus a dedicated out-of-scope portion. Each example is a short natural-language query paired with an intent label. Selected for the step 3 real decision benchmark; the full selection process and licence comparison against the UCI mirror are recorded in `docs/dataset-shortlist.md`.

**Size:** 2,495,390 bytes (exactly)

**SHA-256:** `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`

**Checksum provenance:** the SHA-256 was recorded from the first download (trust on first use), matching a value verified before this script was written. The source is served over HTTPS from GitHub's raw content host, and the checksum is the integrity check on top of that.

**Licence:** CC BY 3.0 Unported, as stated in the `clinc/oos-eval` repository's own `LICENSE` file: https://raw.githubusercontent.com/clinc/oos-eval/master/LICENSE . This is the licence of this exact distribution; the UCI mirror of the same data states CC BY 4.0 instead, and both are recorded (not silently merged) in `docs/dataset-shortlist.md`.

Citation commonly given for this dataset: Larson et al., "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP-IJCNLP 2019 (citation not independently verified in this session).

**Format:** A single JSON file with six top-level keys. In-scope: `train` (15,000 examples), `val` (3,000), `test` (4,500), covering exactly 150 distinct intent labels with exactly 100 balanced training examples per label. Out-of-scope: `oos_train` (100), `oos_val` (100), `oos_test` (1,000), all labelled `oos`. Each example is a 2-element list `[text, intent_label]`.

**Storage:** The corpus is **never committed** to the repository. `data/clinc150/` is covered by the existing `data/` rule in `.gitignore`.

**How to obtain:** Run the following command from the project root:

```bash
python scripts/fetch_clinc150.py
```

This script will:
- Download `data_full.json` directly to `data/clinc150/data_full.json` (plain JSON, no archive)
- Verify the file size and SHA-256 hash
- Skip the download if the file already exists and is valid

To force re-download even if the file exists:

```bash
python scripts/fetch_clinc150.py --force
```

## wordfreq English word list (Step 5b)

- **Source**: `wordfreq` 3.1.1 from PyPI, `top_n_list("en", n)`. Installed by the `experiments` extra and never committed.
- **Licence**: code Apache-2.0; data redistributable under CC BY-SA 4.0, with attribution terms for its sources (read from the package's own metadata on 2026-12-22).
- **Citation**: Robyn Speer (2022), rspeer/wordfreq v3.0, https://doi.org/10.5281/zenodo.7199437

## SNIPS custom intents (Step 7)

- **Source**: https://github.com/sonos/nlu-benchmark, folder `2017-06-custom-intent-engines`, commit `b86ac7f1577868c42158d0dec77db50956046696`. A Git commit identifies the exact content of every file.
- **Licence**: CC0 1.0 Universal (read from the repository's `LICENSE` on 2026-12-23).
- **Content**: English voice-assistant requests of seven kinds, with the words of each field marked. The `train_*_full.json` files are used for training and for 70 development requests; 30 requests per kind are drawn from the 100 in each `validate_*.json` for testing.
- **Preprocessing**: training requests with the same text as a request under test are removed. Spaces around a marked value are dropped.
- **Step 11**: tests on 100 other requests per kind, drawn from the training files, and labels 500 more per kind with a model.
- **How to obtain**: `python scripts/fetch_snips.py`. Never committed.

## CORD v2 receipts (Step 7d)

- **Source**: https://huggingface.co/datasets/naver-clova-ix/cord-v2, revision `7f0115a4b758a71d6473b8d085751692da2fef98`. Original: https://github.com/clovaai/cord.
- **Licence**: CC BY 4.0 (dataset card and original repository, read on 2026-12-25).
- **Credit**: Park, Shin, Lee, Lee, Surh, Seo and Lee, "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing", Document Intelligence Workshop at NeurIPS 2019.
- **Content**: 1,000 Indonesian shop receipts (800 train, 100 validation, 100 test), with OCR words, their positions and labels. Only the labelled words are given, so shop names, addresses and dates are not in the text.
- **Preprocessing**: the words of each receipt, line by line by CORD's row numbers and left to right. An item is a menu group; its fields are its name (`menu.nm`), count (`menu.cnt`) and line price (`menu.price`), without key words. Toppings (`menu.sub_*`), unit prices, discounts and totals are not items. Images are not used.
- **How to obtain**: `python scripts/fetch_cord.py`. Never committed.
