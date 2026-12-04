"""Put the December lounge pictures into the November COLMAP model and onto its viewer timeline.

The November reconstruction keeps its own camera numbers. This rewrites those image ids so they match the
database that also holds the December pictures, then (as a second command) adds the placed December visits
to scene.json without moving the November splats.
"""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/mnt/c/Users/ranji/152")
from memories.colmap_io import parse_cameras, parse_image_cameras, parse_images
from memories.geometry import apply, centers, forwards, fov_y_deg


def db_ids(db: Path) -> dict[str, int]:
    con = sqlite3.connect(db)
    return {name: i for i, name in con.execute("SELECT image_id, name FROM images")}


def remap(src: Path, dst: Path, db: Path) -> None:
    ids = db_ids(db)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "cameras.txt").write_text((src / "cameras.txt").read_text())
    idmap: dict[int, int] = {}
    out = []
    pending = None
    for line in (src / "images.txt").read_text().splitlines():
        if pending is not None:
            out.append(pending)
            out.append(line)
            pending = None
            continue
        p = line.split()
        if len(p) == 10 and p[-1].endswith(".jpg"):
            name = p[-1]
            if name not in ids:
                raise SystemExit(f"{name} is in the November model but not in the database")
            idmap[int(p[0])] = ids[name]
            p[0] = str(ids[name])
            pending = " ".join(p)
        else:
            out.append(line)
    if pending is not None:
        out.append(pending)
    (dst / "images.txt").write_text("\n".join(out) + "\n")

    kept = 0
    points = []
    for line in (src / "points3D.txt").read_text().splitlines():
        p = line.split()
        if len(p) < 8 or line.startswith("#"):
            points.append(line)
            continue
        track = []
        for img, idx in zip(p[8::2], p[9::2]):
            if int(img) in idmap:
                track += [str(idmap[int(img)]), idx]
        if len(track) < 4:
            continue
        points.append(" ".join(p[:8] + track))
        kept += 1
    (dst / "points3D.txt").write_text("\n".join(points) + "\n")
    print(f"remapped {len(idmap)} images, kept {kept} points")


def movement(before: Path, after: Path) -> None:
    a, b = parse_images((before / "images.txt").read_text()), parse_images((after / "images.txt").read_text())
    room = 8.5372
    shift = max(np.linalg.norm(a[n][:3, 3] - b[n][:3, 3]) for n in a) / room
    print(f"November cameras moved {shift:.2e} rooms")
    if shift > 1e-3:
        raise SystemExit("the November cameras moved, so December was not added")


VISITS = (
    ("v5", "d04", "2026-12-01T16:22", "Room Scout walk at 4:22 PM"),
    ("v6", "d05", "2026-12-01T19:08", "Room Scout walk at 7:08 PM"),
    ("v7", "d06", "2026-12-01T19:42", "Room Scout walk at 7:42 PM"),
)


def patch_scene(model_txt: Path, work: Path) -> None:
    poses = parse_images((model_txt / "images.txt").read_text())
    cams = parse_cameras((model_txt / "cameras.txt").read_text())
    scene_path = work / "viewer_data" / "scene.json"
    scene = json.loads(scene_path.read_text())
    M = np.array(json.loads((work / "viewer_frame.json").read_text()))
    objects = list(scene["dates"][0].get("objects") or [])
    dates = [d for d in scene["dates"] if d["id"] not in {v[0] for v in VISITS}]
    for vid, pre, when, note in VISITS:
        splat = work / "viewer_data" / "splats" / f"{vid}.splat"
        if not splat.exists():
            print(f"{vid}: no splat, left off the timeline")
            continue
        names = sorted(n for n in poses if n.startswith(pre + "_"))
        if not names:
            print(f"{vid}: no placed frames")
            continue
        world = apply(M, np.stack([poses[n] for n in names]))
        cam_id = parse_image_cameras((model_txt / "images.txt").read_text())[names[0]]
        f = cams[cam_id].params[0]
        h, w = cams[cam_id].height, cams[cam_id].width
        dates.append({
            "id": vid, "date": when, "note": note, "objects": objects,
            "fov_y": round(fov_y_deg(f, h), 3), "aspect": round(w / h, 5),
            "n_frames": len(names), "cameras": np.round(np.c_[centers(world), forwards(world)][::2], 3).tolist(),
            "splat": f"splats/{vid}.splat", "start_cam": 0,
        })
        print(f"{vid}: {len(names)} frames on the November timeline")
    scene["dates"] = dates
    scene["title"] = "Student lounge, November 18 to December 1"
    scene_path.write_text(json.dumps(scene, indent=1) + "\n")
    print("scene updated")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "remap":
        remap(Path(args[0]), Path(args[1]), Path(args[2]))
    elif cmd == "movement":
        movement(Path(args[0]), Path(args[1]))
    elif cmd == "scene":
        patch_scene(Path(args[0]), Path(args[1]))
    else:
        raise SystemExit("use remap, movement, or scene")
