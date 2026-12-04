"""Drop the December cameras that jumped off the floor.

The December model left a cloud of bad poses under the room. Drawn in order,
those poses are long lines through the lounge. The cameras that stay inside
the render, with short steps, are the walk.
"""
import json
from pathlib import Path

import numpy as np

DT = np.dtype([("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
ROOT = Path("/root/cs152/work/student_lounge/viewer_data")
scene_path = ROOT / "scene.json"
scene = json.loads(scene_path.read_text())
backup = ROOT / "scene.before_path_clean.json"
if not backup.exists():
    backup.write_text(scene_path.read_text())


def longest(points, good, limit):
    best, cur = [], []
    for i in range(len(points)):
        if not good[i]:
            if len(cur) > len(best):
                best = list(cur)
            cur = []
            continue
        if cur and np.linalg.norm(points[i] - points[cur[-1]]) > limit:
            if len(cur) > len(best):
                best = list(cur)
            cur = [i]
            continue
        cur.append(i)
    if len(cur) > len(best):
        best = list(cur)
    return best


for date in scene["dates"]:
    if not str(date["date"]).startswith("2026-12"):
        continue
    cams = np.asarray(date["cameras"], np.float64)
    points = cams[:, :3]
    splat = np.frombuffer((ROOT / date["splat"]).read_bytes(), DT)["pos"]
    lo, hi = np.percentile(splat[:, 1], [15, 85])
    good = (points[:, 1] > lo) & (points[:, 1] < hi + 0.4)
    keep = longest(points, good, 0.9)
    if len(keep) < 20:
        print(f"{date['id']} left unchanged, only {len(keep)} cameras stayed on the floor")
        continue
    date["cameras"] = np.round(cams[keep], 3).tolist()
    print(f"{date['id']} {len(cams)} cameras -> {len(keep)}")

scene_path.write_text(json.dumps(scene, indent=1) + "\n")
print("timeline updated")
