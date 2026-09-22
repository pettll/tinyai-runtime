#!/usr/bin/env python3
"""
Fetch the CLINC150 intent classification dataset for the step 3 decision benchmark.

Downloads data_full.json (150 in-scope intents plus an out-of-scope portion)
directly from the authors' GitHub repository and verifies its integrity. This
is plain JSON, not an archive, so there is no extraction step.

Source: https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json
Licence: CC BY 3.0 Unported, as stated in
https://raw.githubusercontent.com/clinc/oos-eval/master/LICENSE
"""

import argparse
import hashlib
import sys
import urllib.request
import urllib.error
from pathlib import Path


# Expected file size in bytes
EXPECTED_SIZE = 2_495_390

# Expected SHA-256 hash (verified from the source before this script was written)
EXPECTED_SHA256 = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"

SOURCE_URL = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"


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
    """Get the clinc150 data directory path."""
    return get_project_root() / 'data' / 'clinc150'


def get_corpus_path() -> Path:
    """Get the data_full.json file path."""
    return get_data_path() / 'data_full.json'


def download_clinc150(corpus_path: Path, timeout: int = 30) -> bool:
    """
    Download data_full.json from the source URL.

    Args:
        corpus_path: Where to save the downloaded file
        timeout: Download timeout in seconds

    Returns:
        True if successful, False otherwise
    """
    corpus_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        print(f"Downloading CLINC150 from {SOURCE_URL}...", file=sys.stderr)
        with urllib.request.urlopen(SOURCE_URL, timeout=timeout) as response:
            with open(corpus_path, 'wb') as f:
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    f.write(chunk)
        print("Download complete.", file=sys.stderr)
        return True
    except urllib.error.HTTPError as e:
        print(f"Error: HTTP error {e.code} while downloading CLINC150.", file=sys.stderr)
        return False
    except urllib.error.URLError as e:
        print("Error: Failed to download CLINC150. URL is unreachable or invalid.", file=sys.stderr)
        print(f"Details: {e}", file=sys.stderr)
        return False
    except Exception as e:
        print(f"Error: Unexpected error during download: {e}", file=sys.stderr)
        return False


def verify_corpus(corpus_path: Path) -> tuple[bool, str, int]:
    """
    Verify the corpus file.

    Args:
        corpus_path: Path to the data_full.json file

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
        description='Fetch and verify the CLINC150 dataset for the step 3 decision benchmark',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f'Source: {SOURCE_URL}'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force re-download even if file exists and is valid'
    )
    args = parser.parse_args()

    corpus_path = get_corpus_path()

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
            print(f"  Expected size: {EXPECTED_SIZE:,} bytes, got {file_size:,} bytes", file=sys.stderr)
            print(f"  Expected SHA-256: {EXPECTED_SHA256}", file=sys.stderr)
            print(f"  Actual SHA-256:   {sha256_hash}", file=sys.stderr)
            print("Proceeding with re-download...", file=sys.stderr)

    # Clean up old corpus if force is specified
    if args.force and corpus_path.exists():
        print(f"Removing existing corpus due to --force flag...", file=sys.stderr)
        corpus_path.unlink()

    # Download
    if not download_clinc150(corpus_path):
        return 1

    # Verify
    is_valid, sha256_hash, file_size = verify_corpus(corpus_path)
    if not is_valid:
        print(f"Error: Verification failed after download.", file=sys.stderr)
        print(f"  Expected size: {EXPECTED_SIZE:,} bytes, got {file_size:,} bytes", file=sys.stderr)
        print(f"  Expected SHA-256: {EXPECTED_SHA256}", file=sys.stderr)
        print(f"  Actual SHA-256:   {sha256_hash}", file=sys.stderr)
        if corpus_path.exists():
            corpus_path.unlink()
        return 1

    print(f"Corpus verified successfully!", file=sys.stderr)
    print(f"  Path: {corpus_path}", file=sys.stderr)
    print(f"  Size: {file_size:,} bytes", file=sys.stderr)
    print(f"  SHA-256: {sha256_hash}", file=sys.stderr)

    return 0


if __name__ == '__main__':
    sys.exit(main())
