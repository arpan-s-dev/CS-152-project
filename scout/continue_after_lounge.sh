#!/usr/bin/env bash
# What was still queued when the last session stopped:
#   1. wait until the 5-visit student lounge build exits
#   2. render the 3D fly-through
#   3. build Room 326 as two visits and render its fly-through
# The lounge build itself is already running. This script does not restart it.
set -euo pipefail
P=/mnt/c/Users/ranji/152
LOG=~/cs152/work/_exp/continue_after_lounge.log
mkdir -p ~/cs152/work/_exp
exec >> "$LOG" 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }
heavy() { pgrep -f "memories build places/student_lounge|simple_trainer.py|colmap mapper|match_gpu.py|colmap matches_importer" || true; }

say "waiting for the student lounge build to finish"
while pgrep -f "memories build places/student_lounge/manifest.json" >/dev/null; do sleep 60; done
while [ -n "$(heavy)" ]; do say "a heavy job is still running"; sleep 30; done

W=~/cs152/work/student_lounge
ok=1
for i in 1 2 3 4 5; do
  compgen -G "$W/results/v$i/ckpts/ckpt_*_rank0.pt" > /dev/null || ok=0
done
if [ "$ok" != 1 ] || [ ! -f $W/viewer_data/scene.json ]; then
  say "the lounge build stopped before all five visits were exported. fly-through not started."
  ls -d $W/results/v*/ckpts 2>/dev/null || true
  exit 1
fi

say "student lounge fly-through"
GS=~/cs152/third_party/gsplat-v150
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
source $GS/.venv/bin/activate
OUT=$W/flythrough.mp4
if [ ! -f "$OUT" ]; then
  python $P/memories/tools/flythrough.py $W "$OUT" --seconds 40 --path $W/fly_path.json
else
  say "fly-through already exists"
fi

say "Room 326, two visits"
bash $P/scout/build_visits.sh room_326
R=~/cs152/work/room_326
if [ ! -f $R/flythrough.mp4 ]; then
  python $P/memories/tools/flythrough.py $R $R/flythrough.mp4 --seconds 24 --path $R/fly_path.json
fi
say "done"
