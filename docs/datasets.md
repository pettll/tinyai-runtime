# Datasets

This document describes the datasets used for the bit/byte prediction benchmark.

## enwik8

**Source:** http://mattmahoney.net/dc/enwik8.zip

**Description:** enwik8 is the first 100,000,000 bytes of English Wikipedia XML dump, sourced from Matt Mahoney's Large Text Compression Benchmark.

**Size:** 100,000,000 bytes (exactly)

**SHA-256:** `2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8`

**Checksum provenance:** the SHA-256 was recorded from the first download (trust on first use). The source is served over plain HTTP, so the checksum is the integrity check. PENDING: cross-check against an independently published value.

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
