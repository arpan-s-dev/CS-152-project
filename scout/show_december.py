#!/usr/bin/env python3
"""Put the finished December lounge renders on the student lounge timeline."""
import json
import os
import shutil
from pathlib import Path

nov = Path("/root/cs152/work/student_lounge/viewer_data")
dec = Path("/root/cs152/work/lounge_dec1/viewer_data")
scene_path = nov / "scene.json"
four = nov / "scene.four_visits.json"
if not four.exists():
    shutil.copyfile(scene_path, four)
shutil.copyfile(scene_path, nov / "scene.before_december.json")

scene = json.loads(scene_path.read_text())
dec_scene = json.loads((dec / "scene.json").read_text())
ids = ("v5", "v6", "v7")
kept = [d for d in scene["dates"] if d["id"] not in ids]
for date, vid in zip(dec_scene["dates"], ids):
    src = dec / date["splat"]
    dst = nov / "splats" / f"{vid}.splat"
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src, dst)
    row = dict(date)
    row["id"] = vid
    row["splat"] = f"splats/{vid}.splat"
    kept.append(row)
    print(vid, row["date"], row.get("n_frames"), "frames")
kept.sort(key=lambda d: d["date"])
scene["dates"] = kept
scene["title"] = "Student lounge - November 18 to December 1"
scene_path.write_text(json.dumps(scene, indent=1) + "\n")
print("visits", len(kept))
for d in kept:
    print(" ", d["id"], d["date"])
