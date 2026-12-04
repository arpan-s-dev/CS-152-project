"""Line up the December room as one rigid model.

The per-picture registration stretched December. The December model itself is rigid,
and its features match the shared database, so 3D points that both reconstructions
see can carry one similarity into the November room.
"""
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, "/mnt/c/Users/ranji/152")
from scout.place_on_timeline import ROOM, add_visit, umeyama, write_splat

ROOT = Path("/root/cs152/work")
NOV = ROOT / "student_lounge"
DEC = ROOT / "lounge_dec1"
MAX_ID = 2147483647
KEEP = 100000


def to_student(name: str):
    table = {"d00_": "d04_", "d01_": "d05_", "d02_": "d06_"}
    for src, dst in table.items():
        if name.startswith(src):
            return dst + name[4:]
    return None


def keep_scout(name: str):
    if name.startswith(("s0m_", "s0w_")):
        return name
    return None


def load_obs(images: Path, points: Path, rename):
    id_to_name = {}
    pending = False
    with images.open() as handle:
        for line in handle:
            if pending:
                pending = False
                continue
            if len(line) > 400 or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) == 10 and parts[-1].endswith(".jpg"):
                name = rename(parts[-1])
                if name is not None:
                    id_to_name[int(parts[0])] = name
                pending = True
    bags = defaultdict(lambda: ([], []))
    kept = 0
    with points.open() as handle:
        for line in handle:
            if len(line) < 20 or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 10:
                continue
            xyz = (float(parts[1]), float(parts[2]), float(parts[3]))
            ids = parts[8::2]
            kps = parts[9::2]
            for img, kp in zip(ids, kps):
                name = id_to_name.get(int(img))
                if name is None:
                    continue
                bags[name][0].append(int(kp))
                bags[name][1].append(xyz)
                kept += 1
    out = {}
    for name, (idxs, xyzs) in bags.items():
        idx = np.asarray(idxs, np.int32)
        xyz = np.asarray(xyzs, np.float32)
        order = np.argsort(idx, kind="stable")
        out[name] = (idx[order], xyz[order])
    print(f"observations {kept} from {images.parent.name}", flush=True)
    return out


def take(table, name, indices):
    got = table.get(name)
    empty = np.empty((0, 3), np.float32)
    none = np.zeros(len(indices), bool)
    if got is None or len(indices) == 0:
        return empty, none
    idx, xyz = got
    pos = np.searchsorted(idx, indices)
    ok = pos < len(idx)
    pos = np.minimum(pos, len(idx) - 1)
    ok = ok & (idx[pos] == indices)
    return xyz[pos], ok


def collect(dec, scout):
    con = sqlite3.connect(NOV / "colmap/database.db")
    names = dict(con.execute("SELECT image_id, name FROM images"))
    kind = {}
    for iid, name in names.items():
        pre = name.split("_")[0]
        if pre in ("d04", "d05", "d06"):
            kind[iid] = "dec"
        elif pre in ("s0m", "s0w"):
            kind[iid] = "scout"
    got_a, got_b = [], []
    seen = 0
    for pid, blob in con.execute("SELECT pair_id, data FROM two_view_geometries"):
        a, b = divmod(int(pid), MAX_ID)
        ka, kb = kind.get(a), kind.get(b)
        if not ((ka == "dec" and kb == "scout") or (ka == "scout" and kb == "dec")):
            continue
        if blob is None:
            continue
        m = np.frombuffer(blob, np.uint32).reshape(-1, 2)
        if ka == "dec":
            di, si = m[:, 0], m[:, 1]
            dn, sn = names[a], names[b]
        else:
            di, si = m[:, 1], m[:, 0]
            dn, sn = names[b], names[a]
        xyz_d, ok_d = take(dec, dn, di.astype(np.int32))
        xyz_s, ok_s = take(scout, sn, si.astype(np.int32))
        both = ok_d & ok_s
        if not both.any():
            continue
        got_a.append(xyz_d[both])
        got_b.append(xyz_s[both])
        seen += int(both.sum())
    print(f"point pairs seen {seen}", flush=True)
    if seen < 300:
        raise SystemExit("too few shared 3D points")
    src = np.vstack(got_a).astype(np.float64)
    dst = np.vstack(got_b).astype(np.float64)
    if len(src) > KEEP:
        pick = np.random.default_rng(0).choice(len(src), KEEP, replace=False)
        src, dst = src[pick], dst[pick]
    return src, dst


def ransac(src, dst):
    rng = np.random.default_rng(1)
    best_n, best_T = -1, None
    thresh = 0.45
    n = len(src)
    for _ in range(600):
        sel = rng.choice(n, 6, replace=False)
        T = umeyama(src[sel], dst[sel])
        err = np.linalg.norm(src @ T[:3, :3].T + T[:3, 3] - dst, axis=1)
        count = int((err < thresh).sum())
        if count > best_n:
            best_n, best_T = count, T
    err = np.linalg.norm(src @ best_T[:3, :3].T + best_T[:3, 3] - dst, axis=1)
    keep = err < thresh
    for _ in range(4):
        T = umeyama(src[keep], dst[keep])
        err = np.linalg.norm(src @ T[:3, :3].T + T[:3, 3] - dst, axis=1)
        keep = err < thresh
        best_T = T
    med = float(np.median(err[keep])) if keep.any() else 99.0
    return best_T, med, int(keep.sum()), n


def main() -> None:
    dec = load_obs(DEC / "colmap/final_txt/images.txt", DEC / "colmap/final_txt/points3D.txt", to_student)
    scout = load_obs(NOV / "colmap/dec_reg_txt/images.txt", NOV / "colmap/dec_reg_txt/points3D.txt", keep_scout)
    src, dst = collect(dec, scout)
    print(f"using {len(src)} point pairs", flush=True)
    S, med, nin, n = ransac(src, dst)
    scale = float(np.cbrt(np.linalg.det(S[:3, :3])))
    print(f"scale {scale:.3f} inliers {nin}/{n} median {med:.3f} ({med / ROOM:.3f} rooms)", flush=True)
    if nin < 1000 or med / ROOM > 0.08 or not (0.12 <= scale <= 1.8):
        raise SystemExit("the rigid fit does not agree, timeline left as it is")
    Vn = np.array(json.loads((NOV / "viewer_frame.json").read_text()))
    Vd = np.array(json.loads((DEC / "viewer_frame.json").read_text()))
    T = Vn @ S @ np.linalg.inv(Vd)
    scene_file = NOV / "viewer_data/scene.json"
    scene = json.loads(scene_file.read_text())
    nov = np.vstack([
        np.asarray(d["cameras"], np.float64)[:, :3]
        for d in scene["dates"] if str(d["date"]).startswith("2026-11")
    ])
    src_scene_path = DEC / "viewer_data/scene.json"
    if not src_scene_path.exists():
        src_scene_path = DEC / "viewer_data/scene.json.off"
    src_scene = json.loads(src_scene_path.read_text())
    moved = []
    for date in src_scene["dates"]:
        cam = np.asarray(date["cameras"], np.float64)[:, :3]
        moved.append(cam @ T[:3, :3].T + T[:3, 3])
    cams = np.vstack(moved)
    # Nearest November camera, in room units.
    dmin = []
    for i in range(0, len(cams), 8):
        dmin.append(np.linalg.norm(nov - cams[i], axis=1).min())
    near = float(np.median(dmin)) / ROOM
    cent = float(np.linalg.norm(cams.mean(0) - nov.mean(0))) / ROOM
    print(f"camera gap {near:.3f} rooms, centroid {cent:.3f} rooms", flush=True)
    if cent > 1.0:
        raise SystemExit("cameras do not land in the November room, timeline left as it is")
    for i, date in enumerate(src_scene["dates"]):
        vid = f"v{5 + i}"
        write_splat(DEC / f"viewer_data/splats/{date['id']}.splat",
                    NOV / f"viewer_data/splats/{vid}.splat", T)
        add_visit(scene, src_scene, date, vid, T, f"{vid}.splat")
    scene["dates"] = sorted(scene["dates"], key=lambda d: d["date"])
    scene["title"] = "Student lounge - November 18 to December 1"
    scene_file.write_text(json.dumps(scene, indent=1) + "\n")
    print(f"timeline visits {len(scene['dates'])}", flush=True)


if __name__ == "__main__":
    main()
