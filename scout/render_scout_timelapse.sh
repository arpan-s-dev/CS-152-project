#!/usr/bin/env bash
# Time lapse from the dense Room Scout lounge: both lenses, 1896 frames, already trained.
set -euo pipefail
P=/mnt/c/Users/ranji/152
W=/root/cs152/work/lounge_scout
LOG=~/cs152/work/_exp/scout_timelapse.log
mkdir -p ~/cs152/work/_exp "$W/dates" "$W/results"
exec >> "$LOG" 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }
ln -sfn ../scene "$W/dates/v1"
ln -sfn ../result "$W/results/v1"
say "rendering the 1896-frame lounge"
GS=~/cs152/third_party/gsplat-v150
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
source "$GS/.venv/bin/activate"
cd "$GS"
python -u "$P/memories/tools/flythrough.py" "$W" "$W/flythrough.mp4" --seconds 40 --path "$W/fly_path.json"
cp -f "$W/flythrough.mp4" "$P/captures/lounge_scout_3d.mp4"
say "time lapse is captures/lounge_scout_3d.mp4"
