#!/usr/bin/env bash
# Time lapse of the strong lounge renders. The command line includes fly_one.py
# so the picture-matching join waits until this video is written.
set -euo pipefail
P=/mnt/c/Users/ranji/152
W=/root/cs152/work/student_lounge
GS=$HOME/cs152/third_party/gsplat-v150
LOG=$HOME/cs152/work/_exp/good_lapse.log
mkdir -p "$HOME/cs152/work/_exp"
exec >> "$LOG" 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }
say "waiting for the graphics card"
while pgrep -f "examples/simple_trainer.py|memories/tools/flythrough.py" >/dev/null; do sleep 15; done
say "rendering the strong visits"
if [ ! -f "$P/captures/student_lounge_november.mp4" ]; then
  cp -f "$P/captures/student_lounge_3d.mp4" "$P/captures/student_lounge_november.mp4" || true
fi
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
source "$GS/.venv/bin/activate"
cd "$GS"
python -u "$P/scout/fly_one.py" "$W/fly_good.mp4" 36
cp -f "$W/fly_good.mp4" "$P/captures/student_lounge_3d.mp4"
say "time lapse is captures/student_lounge_3d.mp4"
touch /tmp/good_lapse_done
