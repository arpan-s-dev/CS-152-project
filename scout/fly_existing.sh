#!/usr/bin/env bash
# 3D time lapse from the student lounge visits that are already trained (v1 to v4).
# The five-visit rebuild stays running. v5 is in the scene file but has no model yet.
set -euo pipefail
LOG=~/cs152/work/_exp/fly_existing.log
mkdir -p ~/cs152/work/_exp
exec >> "$LOG" 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }

pkill -f "scout/lounge_lapse.sh" || true
say "stopped the waiter for the missing phone copy"

BASE=/root/cs152/work/student_lounge
VIEW=/root/cs152/work/lounge_done
rm -rf "$VIEW"
mkdir -p "$VIEW/viewer_data" "$VIEW/dates" "$VIEW/results"
python3 - <<'PY'
import json
from pathlib import Path
src = json.loads(Path("/root/cs152/work/student_lounge/viewer_data/scene.json").read_text())
keep = [d for d in src["dates"] if d["id"] in {"v1", "v2", "v3", "v4"}]
src["dates"] = keep
src["title"] = "Student lounge"
Path("/root/cs152/work/lounge_done/viewer_data/scene.json").write_text(json.dumps(src))
for d in keep:
    print(d["id"], d.get("date"), flush=True)
PY
for id in v1 v2 v3 v4; do
  ln -s "$BASE/dates/$id" "$VIEW/dates/$id"
  ln -s "$BASE/results/$id" "$VIEW/results/$id"
done

GS=~/cs152/third_party/gsplat-v150
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
source "$GS/.venv/bin/activate"
cd "$GS"
OUT=/mnt/c/Users/ranji/152/captures/student_lounge_3d.mp4
say "rendering $OUT"
python -u /mnt/c/Users/ranji/152/memories/tools/flythrough.py "$VIEW" "$OUT" --seconds 40 --path "$VIEW/fly_path.json"
say "time lapse is captures/student_lounge_3d.mp4"
