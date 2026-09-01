#!/bin/sh

set -eu

if ! uv pip install --system ".[test]"; then
  exit 1
fi

if ! HEAVYEDGE_GPU_DEVICES=$(python3 scripts/cuda-preflight.py --print-devices); then
  exit 2
fi
export HEAVYEDGE_GPU_DEVICES

if ! python3 scripts/cuda-preflight.py; then
  exit 3
fi

if ! python3 -m pip check; then
  exit 4
fi

if ! python3 -m pytest; then
  exit 5
fi
