#!/usr/bin/env python3
"""
Fetch enwik8 corpus for bit/byte prediction benchmark.

Downloads enwik8 (first 100,000,000 bytes of English Wikipedia XML dump)
from Matt Mahoney's Large Text Compression Benchmark, unzips it to data/enwik8,
and verifies its integrity.

Source: http://mattmahoney.net/dc/enwik8.zip
"""

import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
import urllib.error
import zipfile
from pathlib import Path


# Expected file size in bytes
EXPECTED_SIZE = 100_000_000

# Expected SHA-256 hash (computed from verified download)
EXPECTED_SHA256 = "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8"


def compute_sha256(file_path: str) -> str:
    """Compute SHA-256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(file_path, 'rb') as f:
        for byte_block in iter(lambda: f.read(4096), b''):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def get_project_root() -> Path:
    """Get the project root directory (parent of scripts directory)."""
    script_dir = Path(__file__).resolve().parent
    return script_dir.parent


def get_data_path() -> Path:
    """Get the data directory path."""
    return get_project_root() / 'data'


def get_corpus_path() -> Path:
    """Get the enwik8 corpus file path."""
    return get_data_path() / 'enwik8'


def get_zip_path() -> Path:
    """Get the temporary zip file path."""
    return get_data_path() / 'enwik8.zip'


def download_enwik8(zip_path: Path, timeout: int = 30) -> bool:
    """
    Download enwik8 from the source URL.

    Args:
        zip_path: Where to save the downloaded zip file
        timeout: Download timeout in seconds

    Returns:
        True if successful, False otherwise
    """
    url = 'http://mattmahoney.net/dc/enwik8.zip'
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        print(f"Downloading enwik8 from {url}...", file=sys.stderr)
        with urllib.request.urlopen(url, timeout=timeout) as response:
            with open(zip_path, 'wb') as f:
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    f.write(chunk)
        print("Download complete.", file=sys.stderr)
        return True
    except urllib.error.HTTPError as e:
        print(f"Error: HTTP error {e.code} while downloading enwik8.", file=sys.stderr)
        return False
    except urllib.error.URLError as e:
        print("Error: Failed to download enwik8. URL is unreachable or invalid.", file=sys.stderr)
        print(f"Details: {e}", file=sys.stderr)
        return False
    except Exception as e:
        print(f"Error: Unexpected error during download: {e}", file=sys.stderr)
        return False


def unzip_enwik8(zip_path: Path, corpus_path: Path) -> bool:
    """
    Extract enwik8.zip to the corpus location.

    Args:
        zip_path: Path to the zip file
        corpus_path: Where to extract the enwik8 file

    Returns:
        True if successful, False otherwise
    """
    try:
        print(f"Extracting {zip_path} to {corpus_path}...", file=sys.stderr)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # The zip should contain a single file named 'enwik8'
            zip_ref.extractall(corpus_path.parent)
        print("Extraction complete.", file=sys.stderr)
        return True
    except Exception as e:
        print(f"Error: Failed to extract zip file: {e}", file=sys.stderr)
        return False


def verify_corpus(corpus_path: Path) -> tuple[bool, str, int]:
    """
    Verify the corpus file.

    Args:
        corpus_path: Path to the enwik8 file

    Returns:
        Tuple of (is_valid, sha256_hash, file_size)
    """
    if not corpus_path.exists():
        return False, "", 0

    file_size = corpus_path.stat().st_size
    sha256_hash = compute_sha256(str(corpus_path))

    is_valid = (file_size == EXPECTED_SIZE and
                sha256_hash.lower() == EXPECTED_SHA256.lower())

    return is_valid, sha256_hash, file_size


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Fetch and verify enwik8 corpus for bit/byte prediction benchmark',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Source: http://mattmahoney.net/dc/enwik8.zip'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force re-download even if file exists and is valid'
    )
    args = parser.parse_args()

    corpus_path = get_corpus_path()
    zip_path = get_zip_path()

    # Check if corpus already exists and is valid
    if corpus_path.exists() and not args.force:
        is_valid, sha256_hash, file_size = verify_corpus(corpus_path)
        if is_valid:
            print(f"Corpus already exists and is valid.", file=sys.stderr)
            print(f"  Path: {corpus_path}", file=sys.stderr)
            print(f"  Size: {file_size:,} bytes", file=sys.stderr)
            print(f"  SHA-256: {sha256_hash}", file=sys.stderr)
            return 0
        else:
            print(f"Warning: Corpus exists but verification failed.", file=sys.stderr)
            if corpus_path.exists():
                print(f"  Expected size: {EXPECTED_SIZE:,} bytes, got {file_size:,} bytes", file=sys.stderr)
                print(f"  Expected SHA-256: {EXPECTED_SHA256}", file=sys.stderr)
                print(f"  Actual SHA-256:   {sha256_hash}", file=sys.stderr)
            print("Proceeding with re-download...", file=sys.stderr)

    # Clean up old corpus and zip if force is specified
    if args.force:
        if corpus_path.exists():
            print(f"Removing existing corpus due to --force flag...", file=sys.stderr)
            corpus_path.unlink()
        if zip_path.exists():
            zip_path.unlink()

    # Download
    if not download_enwik8(zip_path):
        return 1

    # Extract
    if not unzip_enwik8(zip_path, corpus_path):
        if zip_path.exists():
            zip_path.unlink()
        return 1

    # Verify
    is_valid, sha256_hash, file_size = verify_corpus(corpus_path)
    if not is_valid:
        print(f"Error: Verification failed after download and extraction.", file=sys.stderr)
        print(f"  Expected size: {EXPECTED_SIZE:,} bytes, got {file_size:,} bytes", file=sys.stderr)
        print(f"  Expected SHA-256: {EXPECTED_SHA256}", file=sys.stderr)
        print(f"  Actual SHA-256:   {sha256_hash}", file=sys.stderr)
        if corpus_path.exists():
            corpus_path.unlink()
        if zip_path.exists():
            zip_path.unlink()
        return 1

    # Clean up zip file
    if zip_path.exists():
        zip_path.unlink()

    print(f"Corpus verified successfully!", file=sys.stderr)
    print(f"  Path: {corpus_path}", file=sys.stderr)
    print(f"  Size: {file_size:,} bytes", file=sys.stderr)
    print(f"  SHA-256: {sha256_hash}", file=sys.stderr)

    return 0


if __name__ == '__main__':
    sys.exit(main())
