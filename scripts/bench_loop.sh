#!/usr/bin/env bash
# Times the 1 kHz loop in four versions, on an idle machine and with every core kept busy.
# Run as root (or with CAP_SYS_NICE) or the "realtime" version cannot get real-time priority.
# Usage: scripts/bench_loop.sh [seconds] [output.jsonl]
set -euo pipefail
cd "$(dirname "$0")/.."
SECONDS_EACH=${1:-60} OUT=${2:-results/loop.jsonl}
: > "$OUT"
for load in idle busy; do
  if [ "$load" = busy ]; then
    stress-ng --cpu "$(nproc)" --vm 1 --vm-bytes 256M --quiet & STRESS=$!
    trap 'kill $STRESS 2>/dev/null || true' EXIT
    sleep 1
  fi
  for version in 0 1 2 3; do
    ./build/loop_bench "$version" "$SECONDS_EACH" | sed "s/^{/{\"load\": \"$load\", /" | tee -a "$OUT"
  done
done
