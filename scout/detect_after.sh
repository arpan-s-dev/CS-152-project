#!/usr/bin/env bash
# After the fly-through and Room 326 jobs free the GPU, label lounge frames and write the change report.
set -euo pipefail
LOG=~/cs152/work/_exp/detect_after.log
mkdir -p ~/cs152/work/_exp
exec >> "$LOG" 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }
say "waiting for continue_after_lounge.sh"
while pgrep -f "scout/continue_after_lounge.sh" >/dev/null; do sleep 60; done
while pgrep -f "simple_trainer.py|flythrough.py|match_gpu.py" >/dev/null; do say "GPU still busy"; sleep 30; done

W=~/cs152/work/student_lounge
MODEL=$W/colmap/final_txt
if [ ! -f $MODEL/images.txt ]; then
  say "no COLMAP text model yet, so object changes were not run"
  exit 1
fi
say "detecting objects, every 4th frame"
source ~/cs152/third_party/vision/.venv/bin/activate
python /mnt/c/Users/ranji/152/memories/tools/detect_frames.py $W/frames $W/objects.jsonl --every 4
python /mnt/c/Users/ranji/152/memories/tools/find_changes.py $MODEL $W/objects.jsonl $W/changes.json \
  --visit v1=d00 --visit v2=d01 --visit v3=d02 --visit v4=d03 --visit v5=d04
say "wrote $W/changes.json"
