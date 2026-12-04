#!/usr/bin/env python3
"""Move the Room Scout lounge and the December walks onto the November timeline.

Registration has already placed those pictures in the November COLMAP model. The same
pictures still have their old poses, so the two pose sets are a correspondence. The
similarity that lines the old poses up with the November ones also lines up the
renders, which stay the trained ones.
"""
import json
import shutil
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, "/mnt/c/Users/ranji/152")
from memories.geometry import apply, centers, quat_to_rot, similarity_parts
from memories.splat import SH_C0, Splats, encode, transform

ROOT = Path("/root/cs152/work")
NOV = ROOT / "student_lounge"
ROOM = 8.5372
DT = np.dtype([("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])


def poses_of(path: Path) -> dict[str, np.ndarray]:
    out = {}
    with path.open() as fh:
        for line in fh:
            if len(line) > 400 or line.startswith("#"):
                continue
            p = line.split()
            if len(p) != 10 or not p[9].endswith(".jpg"):
                continue
            w2c = np.eye(4)
            w2c[:3, :3] = quat_to_rot([float(v) for v in p[1:5]])
            w2c[:3, 3] = [float(v) for v in p[5:8]]
            out[p[9]] = np.linalg.inv(w2c)
    return out


def umeyama(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ma, mb = a.mean(0), b.mean(0)
    U, S, Vt = np.linalg.svd((b - mb).T @ (a - ma) / len(a))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ D @ Vt
    scale = np.trace(np.diag(S) @ D) / max(((a - ma) ** 2).sum(1).mean(), 1e-12)
    T = np.eye(4)
    T[:3, :3] = scale * R
    T[:3, 3] = mb - scale * R @ ma
    return T


def fit(src: np.ndarray, dst: np.ndarray):
    keep = np.ones(len(src), bool)
    T = umeyama(src, dst)
    dist = None
    for _ in range(8):
        dist = np.linalg.norm((src @ T[:3, :3].T + T[:3, 3]) - dst, axis=1)
        keep = dist <= max(np.median(dist) * 2.5, 1e-4)
        if int(keep.sum()) < 30:
            break
        T = umeyama(src[keep], dst[keep])
    dist = np.linalg.norm((src @ T[:3, :3].T + T[:3, 3]) - dst, axis=1)
    return T, dist


def viewer_pts(frame: Path, poses: dict, names: list[str]) -> np.ndarray:
    M = np.array(json.loads(frame.read_text()))
    c2w = apply(M, np.stack([poses[n] for n in names]))
    return centers(c2w)


def write_splat(src: Path, dst: Path, T: np.ndarray) -> None:
    if dst.exists() and dst.stat().st_nlink > 1:
        dst.unlink()
    raw = np.frombuffer(src.read_bytes(), DT)
    alpha = np.clip(raw["rgba"][:, 3].astype(np.float64) / 255.0, 1e-4, 1 - 1e-4)
    rgb = raw["rgba"][:, :3].astype(np.float64) / 255.0
    quats = (raw["rot"].astype(np.float64) - 128.0) / 128.0
    splats = Splats(
        raw["pos"].astype(np.float64),
        quats,
        np.log(np.maximum(raw["scale"].astype(np.float64), 1e-8)),
        np.log(alpha / (1.0 - alpha)),
        (rgb - 0.5) / SH_C0,
    )
    dst.write_bytes(encode(transform(T, splats)))


def move_cams(rows: list, T: np.ndarray) -> list:
    cam = np.asarray(rows, dtype=np.float64)
    _, R, _ = similarity_parts(T)
    pos = cam[:, :3] @ T[:3, :3].T + T[:3, 3]
    fwd = cam[:, 3:] @ R.T
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    return np.round(np.c_[pos, fwd], 3).tolist()


def correspond(src_poses, dst_poses, rename) -> list[tuple[str, str]]:
    pairs = []
    for dst_name in dst_poses:
        src_name = rename(dst_name)
        if src_name in src_poses:
            pairs.append((src_name, dst_name))
    return pairs


def same_name(name: str):
    return name if name.startswith(("s0m_", "s0w_")) else None


def dec_name(name: str):
    if name.startswith("d05_"):
        return "d01_" + name[4:]
    if name.startswith("d06_"):
        return "d02_" + name[4:]
    return None


def add_visit(scene, src_scene, src_date, new_id, T, splat_name):
    moved = dict(src_date)
    moved["id"] = new_id
    moved["cameras"] = move_cams(src_date["cameras"], T)
    moved["splat"] = f"splats/{splat_name}"
    moved["start_cam"] = 0
    scene["dates"] = [d for d in scene["dates"] if d["id"] != new_id]
    scene["dates"].append(moved)
    print(f"{new_id} {moved['date']} {moved.get('n_frames')} frames")


def main() -> None:
    registered = poses_of(NOV / "colmap/dec_reg_txt/images.txt")
    print(f"registered pictures {len(registered)}")
    scene_path = NOV / "viewer_data/scene.json"
    backup = NOV / "viewer_data/scene.four_visits.json"
    if not backup.exists():
        shutil.copyfile(scene_path, backup)
    scene = json.loads(scene_path.read_text())
    added = 0

    jobs = (
        ("scout", ROOT / "lounge_scout", same_name, "v8"),
        ("december", ROOT / "lounge_dec1", dec_name, None),
    )
    for label, work, rename, only_id in jobs:
        cands = [p for p in work.glob("**/images.txt") if p.stat().st_size > 1000]
        src_poses = poses_of(max(cands, key=lambda p: p.stat().st_size))
        pairs = correspond(src_poses, registered, rename)
        print(f"{label}: {len(pairs)} pictures in both pose sets")
        if len(pairs) < 40:
            print(f"{label} left off the timeline, too few shared pictures")
            continue
        src_names = [a for a, _ in pairs]
        dst_names = [b for _, b in pairs]
        src_pts = viewer_pts(work / "viewer_frame.json", src_poses, src_names)
        dst_pts = viewer_pts(NOV / "viewer_frame.json", registered, dst_names)
        T, dist = fit(src_pts, dst_pts)
        med = float(np.median(dist))
        print(f"{label}: median pose error {med:.3f} ({med / ROOM:.3f} rooms) on {len(pairs)} pictures")
        if med / ROOM > 0.08:
            print(f"{label} left off the timeline, the poses do not agree")
            continue
        src_scene = json.loads((work / "viewer_data/scene.json").read_text()) if \
            (work / "viewer_data/scene.json").exists() else \
            json.loads((work / "viewer_data/scene.json.off").read_text())
        if label == "scout":
            write_splat(work / "viewer_data/splats/v1.splat", NOV / "viewer_data/splats/v8.splat", T)
            add_visit(scene, src_scene, src_scene["dates"][0], "v8", T, "v8.splat")
            added += 1
        else:
            for i, date in enumerate(src_scene["dates"]):
                vid = f"v{5 + i}"
                write_splat(work / f"viewer_data/splats/{date['id']}.splat",
                            NOV / f"viewer_data/splats/{vid}.splat", T)
                add_visit(scene, src_scene, date, vid, T, f"{vid}.splat")
                added += 1
    if added == 0:
        raise SystemExit("no visit lined up, the timeline was not changed")
    scene["dates"] = sorted(scene["dates"], key=lambda d: d["date"])
    scene["title"] = "Student lounge - November 18 to December 1"
    scene_path.write_text(json.dumps(scene, indent=1) + "\n")
    for place in ("lounge", "lounge_scout", "lounge_dec1"):
        live = ROOT / place / "viewer_data/scene.json"
        if live.exists():
            live.rename(live.with_name("scene.json.off"))
            print(f"hid the separate {place} card")
    print(f"timeline visits {len(scene['dates'])}")


if __name__ == "__main__":
    main()
