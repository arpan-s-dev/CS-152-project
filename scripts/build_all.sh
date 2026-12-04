#!/usr/bin/env bash
# Build several places one after another (one heavy GPU/CPU job at a time). A failure is logged and the queue
# moves on to the next place.   Usage: scripts/build_all.sh table bedroom lounge kitchen
cd "$(dirname "$0")/.." || exit 1
mkdir -p ~/cs152/work/_logs
for p in "$@"; do
  log=~/cs152/work/_logs/build_$p.log
  echo "=== $p  $(date +%H:%M)  (log: $log)"
  t0=$(date +%s)
  bash scripts/build.sh "places/$p/manifest.json" > "$log" 2>&1
  rc=$?
  grep -E "^\[|keyframes|lenses|pairs|PSNR|placed|wrote|FAILED|cached:" "$log" | grep -v "start$" | sed 's/^/  /'
  echo "=== $p  exit $rc  $(( ($(date +%s) - t0) / 60 )) min"
done
