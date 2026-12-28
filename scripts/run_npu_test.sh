#!/bin/bash
# Step 9: time the small byte network on this Mac's CPU, GPU and Neural Engine.
# Needs results/npu/byte-seed1.npz, byte-seed1.json and test-slice.bin.
# Asks once for your password: powermetrics needs sudo for the energy readings.
set -euo pipefail
cd "$(dirname "$0")/.."
git pull --ff-only
# coremltools 9.0 ships its native Core ML parts only for some Python versions,
# not 3.14, so use an older Python.
PY=""
for v in 3.13 3.12 3.11; do
  if command -v "python$v" >/dev/null; then PY="python$v"; break; fi
  if [ -x "/opt/homebrew/opt/python@$v/bin/python$v" ]; then PY="/opt/homebrew/opt/python@$v/bin/python$v"; break; fi
done
if [ -z "$PY" ]; then
  echo "Needs Python 3.11 to 3.13 for Core ML. Install one with: brew install python@3.12"
  exit 1
fi
echo "Using $PY"
"$PY" -m venv --clear .venv-npu
.venv-npu/bin/pip install -q --upgrade pip
.venv-npu/bin/pip install -q "coremltools==9.0" numpy
.venv-npu/bin/python -c "import coremltools.libcoremlpython" || { echo "coremltools has no Core ML parts for this Python"; exit 1; }
echo "The energy readings need your Mac password once:"
sudo -v
( while true; do sudo -n true; sleep 50; done ) &
KEEP=$!
trap 'kill $KEEP 2>/dev/null' EXIT
.venv-npu/bin/python experiments/npu_benchmark.py "$@"
