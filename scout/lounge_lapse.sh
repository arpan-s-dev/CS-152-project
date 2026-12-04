#!/usr/bin/env bash
# Two new Room Scout walks of the student lounge, as one 3D time lapse.
# Copies must already be running or finished (captures/live/s20261201_194229 and s20261201_194551).
# The five-visit rebuild is using the machine. This waits for the copies, then pauses that rebuild,
# builds just these two walks, renders the fly-through, and starts the five-visit rebuild again.
set -euo pipefail
P=/mnt/c/Users/ranji/152
LOG=~/cs152/work/_exp/lounge_lapse.log
mkdir -p ~/cs152/work/_exp "$P/places/lounge_lapse"
exec >> "$LOG" 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }

say "waiting for the two recordings to finish copying"
for i in $(seq 1 180); do
  if grep -q "pull done" ~/cs152/work/_exp/pull_lapse.log 2>/dev/null; then
    break
  fi
  sleep 20
done
grep -q "pull done" ~/cs152/work/_exp/pull_lapse.log
say "copies are in"

source ~/cs152/app-venv/bin/activate
python - <<'PY'
import json, subprocess
from pathlib import Path
root = Path("/mnt/c/Users/ranji/152")
jobs = [
    ("s20261201_194229", root / "captures/room_G_scout.mp4", "v1", "2026-12-01T19:42"),
    ("s20261201_194551", root / "captures/room_H_scout.mp4", "v2", "2026-12-01T19:45"),
]
captures = []
for session, out, vid, when in jobs:
    src = root / "captures/live" / session
    names, focals = [], []
    for line in (src / "events.jsonl").read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        if o.get("type") != "frame":
            continue
        names.append(o["name"])
        k = o["k"]
        focals.append(k[0] / max(k[4], k[5]))
    if not names:
        raise SystemExit(f"{session} has no frames")
    lst = Path(f"/tmp/{session}.ffconcat")
    body = "".join(f"file '{src / n}'\nduration 0.1\n" for n in names)
    body += f"file '{src / names[-1]}'\n"
    lst.write_text(body)
    if not out.exists() or out.stat().st_size < 1_000_000:
        subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                               "-vf", "transpose=1", "-r", "10", "-c:v", "libx264", "-crf", "18",
                               "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(out)])
    focal = sorted(focals)[len(focals) // 2]
    print(f"{vid}: {len(names)} frames, focal {focal:.4f}, video {out.stat().st_size/1e6:.0f} MB")
    captures.append({
        "id": vid, "when": when, "video": f"../../captures/{out.name}", "focal": round(focal, 4),
        "note": "Room Scout walk for the time lapse, main lens",
        "objects": ["daylight outside", "blue column", "vending machine", "notice board", "coat rack", "tables"],
    })
manifest = {
    "place": "lounge_lapse",
    "title": "Student lounge, two walks on Dec 1",
    "target_fps": 5,
    "poses": "sfm",
    "splat_steps": 30000,
    "captures": captures,
    "clips": [],
}
(root / "places/lounge_lapse/manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
print("manifest written")
PY

say "pausing the five-visit rebuild so these two walks can use the machine"
# The waiting scripts would treat a stopped build as finished. Stop them first.
pkill -f "scout/continue_after_lounge.sh" || true
pkill -f "scout/detect_after.sh" || true
sleep 1
pkill -f "memories build places/student_lounge/manifest.json" || true
sleep 2
while pgrep -f "colmap mapper|simple_trainer.py" >/dev/null; do say "waiting for the old job to exit"; sleep 3; done

say "building the two-walk lounge"
cd "$P"
python -u -m memories build places/lounge_lapse/manifest.json

say "3D time lapse"
GS=~/cs152/third_party/gsplat-v150
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
source "$GS/.venv/bin/activate"
W=~/cs152/work/lounge_lapse
python "$P/memories/tools/flythrough.py" "$W" "$W/flythrough.mp4" --seconds 24 --path "$W/fly_path.json"
cp -f "$W/flythrough.mp4" "$P/captures/lounge_lapse_3d.mp4"
say "time lapse is captures/lounge_lapse_3d.mp4"

say "starting the five-visit rebuild again (its match step is kept)"
source ~/cs152/app-venv/bin/activate
cd "$P"
setsid python -u -m memories build places/student_lounge/manifest.json \
  > ~/cs152/work/student_lounge/logs/build_5visits_resume.log 2>&1 < /dev/null &
say "five-visit rebuild pid $!"
say "done"
