"""Move the December render into the November room if the new poses agree."""
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, "/mnt/c/Users/ranji/152")
from scout.place_on_timeline import (
    ROOM, add_visit, correspond, fit, poses_of, viewer_pts, write_splat,
)

ROOT = Path("/root/cs152/work")
NOV = ROOT / "student_lounge"
MODEL = NOV / "colmap/dec_via_scout_txt/images.txt"


def dec_name(name: str):
    table = {"d04_": "d00_", "d05_": "d01_", "d06_": "d02_"}
    for src, dst in table.items():
        if name.startswith(src):
            return dst + name[4:]
    return None


def main() -> None:
    registered = poses_of(MODEL)
    work = ROOT / "lounge_dec1"
    cands = [p for p in work.glob("**/images.txt") if p.stat().st_size > 1000]
    src_poses = poses_of(max(cands, key=lambda p: p.stat().st_size))
    pairs = correspond(src_poses, registered, dec_name)
    print(f"shared pictures {len(pairs)}")
    if len(pairs) < 40:
        raise SystemExit("too few December pictures placed")
    src_names = [a for a, _ in pairs]
    dst_names = [b for _, b in pairs]
    src_pts = viewer_pts(work / "viewer_frame.json", src_poses, src_names)
    dst_pts = viewer_pts(NOV / "viewer_frame.json", registered, dst_names)
    T, dist = fit(src_pts, dst_pts)
    med = float(np.median(dist)) / ROOM
    print(f"median pose error {med:.3f} rooms on {len(pairs)} pictures")
    if med > 0.08:
        raise SystemExit("December poses still do not agree, timeline left as it is")
    scene_path = work / "viewer_data/scene.json"
    if not scene_path.exists():
        scene_path = work / "viewer_data/scene.json.off"
    src_scene = json.loads(scene_path.read_text())
    scene_file = NOV / "viewer_data/scene.json"
    scene = json.loads(scene_file.read_text())
    for i, date in enumerate(src_scene["dates"]):
        vid = f"v{5 + i}"
        write_splat(work / f"viewer_data/splats/{date['id']}.splat",
                    NOV / f"viewer_data/splats/{vid}.splat", T)
        add_visit(scene, src_scene, date, vid, T, f"{vid}.splat")
    scene["dates"] = sorted(scene["dates"], key=lambda d: d["date"])
    scene["title"] = "Student lounge - November 18 to December 1"
    scene_file.write_text(json.dumps(scene, indent=1) + "\n")
    print(f"timeline visits {len(scene['dates'])}")


if __name__ == "__main__":
    main()
