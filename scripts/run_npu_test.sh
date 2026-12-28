#!/bin/bash
# Step 9: time the small byte network on this Mac's CPU, GPU and Neural Engine.
# Needs results/npu/byte-seed1.npz, byte-seed1.json and test-slice.bin.
# Asks once for your password: powermetrics needs sudo for the energy readings.
set -euo pipefail
cd "$(dirname "$0")/.."
git pull --ff-only
python3 -m venv .venv-npu
.venv-npu/bin/pip install -q --upgrade pip
.venv-npu/bin/pip install -q "coremltools==9.0" numpy
echo "The energy readings need your Mac password once:"
sudo -v
( while true; do sudo -n true; sleep 50; done ) &
KEEP=$!
trap 'kill $KEEP 2>/dev/null' EXIT
.venv-npu/bin/python experiments/npu_benchmark.py "$@"
