#!/usr/bin/env bash
# CUDA benchmark matrix. Must be run on a machine with an NVIDIA GPU + CUDA toolkit.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BIN="${1:-build-cuda/rainbow}"
OUT="${2:-results}"
REPS="${REPS:-5}"
THREADS="${THREADS:-1,2,4,8}"
BLOCKS="${BLOCKS:-128,256,512}"
HW_ARGS=()
if [[ -n "${HARDWARE_LABEL:-}" ]]; then
    HW_ARGS=(--hardware-label "$HARDWARE_LABEL")
fi

mkdir -p "$OUT/raw" inputs

echo "== CUDA + same-host CPU matrix =="
"$BIN" --mode benchmark --operation all \
    --repetitions "$REPS" --threads "$THREADS" --block-size "$BLOCKS" \
    --batch-size 256 --target-mode random \
    --start-keys inputs/start_keys.bin --output "$OUT" "${HW_ARGS[@]}"

echo "== CUDA lookup with growing batch size =="
for B in 64 256 1024; do
    "$BIN" --mode cuda --operation lookup --batch-size "$B" \
        --block-size "$BLOCKS" --repetitions 3 --target-mode random \
        --start-keys inputs/start_keys.bin --output "$OUT" "${HW_ARGS[@]}"
done

echo "== plots =="
python3 scripts/plot_results.py --input "$OUT/raw" --output "$OUT/plots"
