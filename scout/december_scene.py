"""Write the December visits (v5, v6, v7) into the student lounge's scene.json after they were trained in the
November space. Cameras come from the November model they were registered into (colmap/dec_reg_txt), moved into
the viewer frame with viewer_frame.json, exactly as the November visits' cameras were.

Some December pictures registered with a wrong pose: a jump across the room or a turn of 160 degrees between two
frames a fifth of a second apart. Those cameras smear the splat, so walk_keep drops them before training.

Usage: python3 december_scene.py [--check]   (--check only compares November v4's cameras with scene.json)
       python3 december_scene.py keep d04    (prints the pictures of one walk that pass walk_keep)"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

W = Path("/root/cs152/work/student_lounge")
VISITS = {"v5": "d04", "v6": "d05", "v7": "d06"}     # visit id -> frame prefix
STEPS = 30000
ROOM = 8.5372                                        # viewer units per room (scene.json room_scale)


def read_model(txt: Path):
    cams, imgs = {}, {}
    for line in open(txt / "cameras.txt"):
        if line.startswith("#"):
            continue
        p = line.split()
        cams[int(p[0])] = (int(p[2]), int(p[3]), [float(x) for x in p[4:]])
    lines = [l for l in open(txt / "images.txt") if not l.startswith("#")]
    for i in range(0, len(lines), 2):
        p = lines[i].split()
        if len(p) < 10:
            continue
        qw, qx, qy, qz, tx, ty, tz = (float(x) for x in p[1:8])
        R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                      [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                      [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
        c2w = np.eye(4)
        c2w[:3, :3] = R.T
        c2w[:3, 3] = -R.T @ np.array([tx, ty, tz])
        imgs[p[9]] = (c2w, int(p[8]))
    return cams, imgs


def viewer_cams(M: np.ndarray, c2ws: list) -> list:
    """[[x, y, z, fx, fy, fz], ...] in the viewer frame: position and viewing direction (camera +z)."""
    s = np.cbrt(np.linalg.det(M[:3, :3]))
    R = M[:3, :3] / s
    out = []
    for c in c2ws:
        p = M[:3, :3] @ c[:3, 3] + M[:3, 3]
        f = R @ c[:3, 2]
        f = f / np.linalg.norm(f)
        out.append([round(float(v), 3) for v in (*p, *f)])
    return out


def walk_keep(c: np.ndarray, f: np.ndarray, num: np.ndarray, step_max: float = 0.08, turn_max: float = 35.0,
              min_run: int = 8) -> np.ndarray:
    """Which cameras of one walk to keep. c: positions in rooms, f: unit viewing directions, num: frame numbers,
    all in frame order. Two neighbouring frames link when the camera moved at most step_max rooms and turned at most
    turn_max degrees per frame between them. A frame is kept when its run of linked frames is at least min_run long.
    On the November walks this keeps 92 to 100 percent of the frames."""
    if len(c) == 0:
        return np.zeros(0, bool)
    steps = np.linalg.norm(np.diff(c, axis=0), axis=1)
    turns = np.degrees(np.arccos(np.clip((f[1:] * f[:-1]).sum(1), -1.0, 1.0)))
    gap = np.maximum(np.diff(num), 1)
    link = (steps <= step_max * gap) & (turns <= turn_max * gap)
    keep = np.zeros(len(c), bool)
    start = 0
    for i in range(1, len(c) + 1):
        if i == len(c) or not link[i - 1]:
            if i - start >= min_run:
                keep[start:i] = True
            start = i
    return keep


def kept_names(M: np.ndarray, imgs: dict, prefix: str) -> list:
    """The pictures of one walk (names starting with prefix_) whose cameras pass walk_keep."""
    names = sorted(n for n in imgs if n.startswith(prefix + "_"))
    s = np.cbrt(np.linalg.det(M[:3, :3]))
    c = np.array([imgs[n][0][:3, 3] for n in names]) * s / ROOM
    f = np.array([imgs[n][0][:3, 2] for n in names])
    num = np.array([int(re.findall(r"(\d+)\.jpg$", n)[0]) for n in names])
    return [n for n, k in zip(names, walk_keep(c, f, num)) if k]


def main() -> None:
    M = np.array(json.loads((W / "viewer_frame.json").read_text()))
    cams, imgs = read_model(W / "colmap" / "dec_reg_txt")
    if sys.argv[1:2] == ["keep"]:
        print("\n".join(kept_names(M, imgs, sys.argv[2])))
        return
    scene_path = W / "viewer_data" / "scene.json"
    scene = json.loads(scene_path.read_text())
    by_id = {d["id"]: d for d in scene["dates"]}

    # self-check: November v4's cameras, recomputed the same way, must land where scene.json already has them
    v4 = sorted(n for n in imgs if n.startswith("d03"))
    mine = np.array(viewer_cams(M, [imgs[n][0] for n in v4]))[:, :3]
    theirs = np.array(by_id["v4"]["cameras"])[:, :3]
    gap = np.median(np.min(np.linalg.norm(theirs[:, None] - mine[None], axis=2), axis=1))
    print(f"check: November v4 cameras land {gap:.4f} viewer units from scene.json (room {scene['room_scale']})")
    if gap > 0.01 * scene["room_scale"]:
        raise SystemExit("cameras do not match the existing scene: not writing anything")
    if "--check" in sys.argv:
        return

    for vid, pre in VISITS.items():
        names = kept_names(M, imgs, pre)                     # the pictures it was trained on
        d = by_id[vid]
        w, h, prm = cams[imgs[names[0]][1]]
        f = prm[0]
        stats = json.loads((W / "results" / vid / "stats" / f"val_step{STEPS - 1}.json").read_text())
        splat = json.loads((W / "viewer_data" / "splats" / f"{vid}.splat.json").read_text())
        d.update({k: v for k, v in splat.items() if k != "psnr_error"})
        d["quality"] = {k: round(float(stats[k]), 4) for k in ("psnr", "ssim", "lpips", "num_GS") if k in stats}
        d["cameras"] = viewer_cams(M, [imgs[n][0] for n in names[::2]])   # every 2nd frame, like the other visits
        d["n_frames"] = len(names)
        d["fov_y"] = round(math.degrees(2 * math.atan(h / 2 / f)), 3)
        d["aspect"] = round(w / h, 4)
        d["splat"] = f"splats/{vid}.splat"
        d["note"] = d.get("note", "").replace(" (trained in the November space)", "") + " (trained in the November space)"
        print(f"{vid}: {len(names)} frames, PSNR {d['quality'].get('psnr')}, {d['n_splats']:,} splats")
    scene_path.write_text(json.dumps(scene))
    print("wrote", scene_path)


if __name__ == "__main__":
    main()
