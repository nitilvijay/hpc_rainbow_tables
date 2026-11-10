#!/usr/bin/env bash
# CPU benchmark matrix. Run from anywhere; paths are resolved from the repo root.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BIN="${1:-build/rainbow}"
OUT="${2:-results}"
REPS="${REPS:-5}"
THREADS="${THREADS:-1,2,4,8}"
HW_ARGS=()
if [[ -n "${HARDWARE_LABEL:-}" ]]; then
    HW_ARGS=(--hardware-label "$HARDWARE_LABEL")
fi

mkdir -p "$OUT/raw" inputs

echo "== main matrix: generation and lookup, random targets =="
"$BIN" --mode benchmark --operation all \
    --repetitions "$REPS" --threads "$THREADS" \
    --batch-size 256 --target-mode random \
    --start-keys inputs/start_keys.bin --output "$OUT" "${HW_ARGS[@]}"

echo "== guaranteed-hit lookup validation =="
"$BIN" --mode benchmark --operation lookup \
    --repetitions "$REPS" --threads "$THREADS" \
    --batch-size 256 --target-mode hit \
    --start-keys inputs/start_keys.bin --output "$OUT" "${HW_ARGS[@]}"

echo "== recovery success versus number of tables =="
for L in 1 2 4; do
    "$BIN" --mode sequential --operation lookup --tables "$L" \
        --repetitions 3 --batch-size 256 --target-mode random \
        --start-keys "inputs/start_keys_L${L}.bin" --output "$OUT" "${HW_ARGS[@]}"
done

echo "== lookup batch-size scaling =="
for B in 64 1024; do
    "$BIN" --mode benchmark --operation lookup --batch-size "$B" \
        --repetitions 3 --threads 1,8 --target-mode random \
        --start-keys inputs/start_keys.bin --output "$OUT" "${HW_ARGS[@]}"
done

echo "== plots =="
python3 scripts/plot_results.py --input "$OUT/raw" --output "$OUT/plots"
