#!/bin/sh
# Measure CPU (all cores) vs pure-C Metal GPU across the crossover zone
# using bench-lanczos's built-in Generator v3 (no external .lcmat needed).
#
# Usage (from repository root, after `make bench-lanczos`):
#   sh tools/metal-crossover.sh
#   sh tools/metal-crossover.sh --repeat 3
#   sh tools/metal-crossover.sh --rows "16000 32000 64000 128000"
set -eu

BIN="${BENCH_LANCZOS:-./bench-lanczos}"
THREADS="$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 8)"
REPEAT=1
ROWS_LIST="16000 24000 32000 40000 48000 64000 82000 112000 155000 224000 376000"

usage() {
  echo "usage: $0 [--threads N] [--repeat N] [--rows \"R1 R2 ...\"] [--bin PATH]" >&2
}

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --threads) [ $# -ge 2 ] || { usage; exit 2; }; THREADS="$2"; shift 2 ;;
    --repeat)  [ $# -ge 2 ] || { usage; exit 2; }; REPEAT="$2"; shift 2 ;;
    --rows)    [ $# -ge 2 ] || { usage; exit 2; }; ROWS_LIST="$2"; shift 2 ;;
    --bin)     [ $# -ge 2 ] || { usage; exit 2; }; BIN="$2"; shift 2 ;;
    *) usage; exit 2 ;;
  esac
done

case "$THREADS" in
  ''|*[!0-9]*|0) echo "error: --threads must be a positive integer: $THREADS" >&2; exit 2 ;;
esac

if [ ! -x "$BIN" ]; then
  echo "error: $BIN not found or not executable (run 'make bench-lanczos' first)" >&2
  exit 1
fi

CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)"
echo "Host: $CHIP | CPU threads: $THREADS (production policy) | repeats: $REPEAT"
printf "%8s  %6s  %10s  %10s  %10s  %9s  %10s\n" \
  "rows" "weight" "CPU wall" "CPU eff" "Metal wall" "speedup" "Metal CPU"

for R in $ROWS_LIST; do
  OUT="$("$BIN" --rows "$R" --threads "$THREADS" --metal --repeat "$REPEAT")"
  W="$(printf '%s\n' "$OUT" | awk '/^Synthetic matrix:/ { gsub(/[()]/, "", $10); sub(/\/column;/, "", $10); print $10; exit }')"
  CPU_LINE="$(printf '%s\n' "$OUT" | awk -v t="$THREADS" '$1 == t { print $2, $3; exit }')"
  GPU_LINE="$(printf '%s\n' "$OUT" | awk '$1 == "metal" { print $3, $NF; exit }')"
  CPU_EFF="$(printf '%s\n' "$CPU_LINE" | awk '{ print $1 }')"
  CPU_WALL="$(printf '%s\n' "$CPU_LINE" | awk '{ sub(/s$/, "", $2); print $2 }')"
  GPU_WALL="$(printf '%s\n' "$GPU_LINE" | awk '{ sub(/s$/, "", $1); print $1 }')"
  GPU_CPU="$(printf '%s\n' "$GPU_LINE" | awk '{ sub(/s$/, "", $2); print $2 }')"
  SPEEDUP="$(awk -v c="$CPU_WALL" -v g="$GPU_WALL" 'BEGIN { if (g > 0) printf "%.2fx", c / g; else print "-" }')"
  printf "%8s  %6s  %9ss  %9sT  %9ss  %9s  %9ss\n" \
    "$R" "$W" "$CPU_WALL" "$CPU_EFF" "$GPU_WALL" "$SPEEDUP" "$GPU_CPU"
done
