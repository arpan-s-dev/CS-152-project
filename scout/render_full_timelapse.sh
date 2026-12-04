#!/usr/bin/env bash
# After December has been added to the November lounge, render one time lapse that uses every visit,
# including the November walks that already have the dense models.
set -euo pipefail
P=/mnt/c/Users/ranji/152
W=/root/cs152/work/student_lounge
LOG=~/cs152/work/_exp/full_timelapse.log
mkdir -p ~/cs152/work/_exp
exec >> "$LOG" 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }

say "waiting for December to join the November model"
while pgrep -f "scout/add_december.sh" >/dev/null; do sleep 30; done
while pgrep -f "simple_trainer.py|match_gpu.py" >/dev/null; do say "GPU still busy"; sleep 20; done

python3 - <<'PY'
import json
from pathlib import Path
w = Path("/root/cs152/work/student_lounge")
scene = json.loads((w / "viewer_data" / "scene.json").read_text())
ids = [d["id"] for d in scene["dates"]]
need = ["v1", "v2", "v3", "v4", "v5", "v6", "v7"]
missing = [i for i in need if i not in ids or not (w / "viewer_data" / "splats" / f"{i}.splat").exists()]
print("visits", ids)
if missing:
    raise SystemExit(f"not ready, missing {missing}")
for d in scene["dates"]:
    print(d["id"], d.get("date"), d.get("n_frames"), "frames")
PY

say "rendering the full time lapse"
GS=~/cs152/third_party/gsplat-v150
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
source $GS/.venv/bin/activate
cd $GS
OUT=$P/captures/student_lounge_3d.mp4
cp -f "$OUT" $P/captures/student_lounge_november.mp4 || true
python -u $P/memories/tools/flythrough.py $W $W/flythrough.mp4 --seconds 45 --path $W/fly_path.json
cp -f $W/flythrough.mp4 "$OUT"
say "time lapse is captures/student_lounge_3d.mp4"
