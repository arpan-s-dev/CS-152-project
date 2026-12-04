#!/usr/bin/env bash
# 3D model of the three Dec 1 student lounge walks that are already on disk.
# The five-visit rebuild is in COLMAP. This pauses it, builds this smaller model, then starts that rebuild again.
set -euo pipefail
P=/mnt/c/Users/ranji/152
LOG=~/cs152/work/_exp/lounge_dec1.log
mkdir -p ~/cs152/work/_exp "$P/places/lounge_dec1"
exec >> "$LOG" 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }

say "making the 7:42 walk into a video"
source ~/cs152/app-venv/bin/activate
python - <<'PY'
import json, subprocess
from pathlib import Path
root = Path("/mnt/c/Users/ranji/152")
src = root / "captures/live/s20261201_194229"
out = root / "captures/room_G_scout.mp4"
names, focals = [], []
for line in (src / "events.jsonl").read_text(encoding="utf-8").splitlines():
    o = json.loads(line)
    if o.get("type") != "frame":
        continue
    names.append(o["name"])
    k = o["k"]
    focals.append(k[0] / max(k[4], k[5]))
if not names:
    raise SystemExit("the 7:42 recording has no frames")
lst = Path("/tmp/s20261201_194229.ffconcat")
body = "".join(f"file '{src / n}'\nduration 0.1\n" for n in names)
body += f"file '{src / names[-1]}'\n"
lst.write_text(body)
if not out.exists() or out.stat().st_size < 1_000_000:
    subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                           "-vf", "transpose=1", "-r", "10", "-c:v", "libx264", "-crf", "18",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(out)])
focal = sorted(focals)[len(focals) // 2]
print(f"7:42 walk: {len(names)} frames, focal {focal:.4f}, video {out.stat().st_size/1e6:.0f} MB", flush=True)
objects = ["daylight outside", "safety jackets", "wet floor sign", "blue column",
           "vending machine", "notice board", "coat rack", "tables"]
manifest = {
    "place": "lounge_dec1",
    "title": "Student lounge, three walks on Dec 1",
    "target_fps": 5,
    "poses": "sfm",
    "splat_steps": 30000,
    "captures": [
        {"id": "v1", "when": "2026-12-01T16:22", "video": "../../captures/room_E_scout.mp4",
         "focal": 0.6882, "note": "Room Scout walk at 4:22 PM, main lens", "objects": objects},
        {"id": "v2", "when": "2026-12-01T19:08", "video": "../../captures/room_F_scout.mp4",
         "focal": 0.6866, "note": "Room Scout walk at 7:08 PM, main lens", "objects": objects},
        {"id": "v3", "when": "2026-12-01T19:42", "video": "../../captures/room_G_scout.mp4",
         "focal": round(focal, 4), "note": "Room Scout walk at 7:42 PM, main lens", "objects": objects},
    ],
    "clips": [],
}
path = root / "places/lounge_dec1/manifest.json"
path.write_text(json.dumps(manifest, indent=1) + "\n")
print("manifest written", flush=True)
PY

say "pausing the five-visit rebuild so this model can use the machine"
pkill -f "scout/continue_after_lounge.sh" || true
pkill -f "scout/detect_after.sh" || true
sleep 1
pkill -f "memories build places/student_lounge/manifest.json" || true
sleep 2
pkill -f "colmap mapper --database_path /root/cs152/work/student_lounge" || true
while pgrep -f "colmap mapper --database_path /root/cs152/work/student_lounge|simple_trainer.py" >/dev/null; do
  say "waiting for the old job to exit"
  sleep 3
done

say "building the Dec 1 lounge"
cd "$P"
if python -u -m memories build places/lounge_dec1/manifest.json; then
  say "model built"
  GS=~/cs152/third_party/gsplat-v150
  export CUDA_HOME=/usr/local/cuda-12.8
  export PATH="$CUDA_HOME/bin:$PATH"
  source "$GS/.venv/bin/activate"
  cd "$GS"
  W=~/cs152/work/lounge_dec1
  if python "$P/memories/tools/flythrough.py" "$W" "$W/flythrough.mp4" --seconds 30 --path "$W/fly_path.json"; then
    cp -f "$W/flythrough.mp4" "$P/captures/lounge_dec1_3d.mp4"
    say "time lapse is captures/lounge_dec1_3d.mp4"
  else
    say "fly-through did not render"
  fi
else
  say "build failed"
fi

say "starting the five-visit rebuild again (its match step is kept)"
source ~/cs152/app-venv/bin/activate
cd "$P"
setsid python -u -m memories build places/student_lounge/manifest.json \
  > ~/cs152/work/student_lounge/logs/build_5visits_resume.log 2>&1 < /dev/null &
say "five-visit rebuild pid $!"
say "done"
