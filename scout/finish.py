"""After the 3D reconstruction: put it in real metres with gravity up (using the positions the phone measured), and write
what the viewer needs.

  python finish.py place <work>                          pick the model, align it, prepare the training folder
  python finish.py split <work> <place.json>             one dates/<id> folder per visit, same reconstruction
  python finish.py scene <work> <place.json>             scene.json, picture and Prolog facts for the viewer
  python finish.py spots <work> <place.json> <out.json>  time-lapse spots: views every visit filmed

Pure maths on top (tested in test_scout.py); files only in the two commands."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import rot  # noqa: E402


# ---------- pure core ------------------------------------------------------------------------------------------------
def umeyama(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Best 4x4 similarity (scale, rotation, shift) taking points a to points b."""
    ma, mb = a.mean(0), b.mean(0)
    U, S, Vt = np.linalg.svd((b - mb).T @ (a - ma) / len(a))
    D = np.diag([1, 1, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / ((a - ma) ** 2).sum(1).mean()
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = s * R, mb - s * R @ ma
    return T


def move(T: np.ndarray, x: np.ndarray) -> np.ndarray:
    return x @ T[:3, :3].T + T[:3, 3]


def align(a: np.ndarray, b: np.ndarray, rounds: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Similarity a -> b that ignores the worst fits (the phone's drift, or a wrong picture). Returns (T, distances)."""
    keep = np.ones(len(a), bool)
    T = umeyama(a, b)
    for _ in range(rounds):
        d = np.linalg.norm(move(T, a) - b, axis=1)
        keep = d <= max(np.median(d) * 2.5, 1e-6)
        T = umeyama(a[keep], b[keep])
    return T, np.linalg.norm(move(T, a) - b, axis=1)


def parse_images(text: str) -> dict[str, tuple[np.ndarray, int]]:
    """COLMAP images.txt -> {name: (camera -> world 4x4, camera id)}."""
    lines = [l for l in text.splitlines() if not l.startswith("#")]
    out = {}
    for l in lines[0::2]:
        p = l.split()
        if len(p) != 10:
            continue
        w, x, y, z = (float(v) for v in p[1:5])
        T = np.eye(4)
        T[:3, :3] = rot([x, y, z, w]).T
        T[:3, 3] = -T[:3, :3] @ np.array([float(v) for v in p[5:8]])
        out[p[9]] = (T, int(p[8]))
    return out


def parse_cameras(text: str) -> dict[int, dict]:
    rows = [l.split() for l in text.splitlines() if l.strip() and not l.startswith("#")]
    return {int(p[0]): {"model": p[1], "w": int(p[2]), "h": int(p[3]), "params": [float(v) for v in p[4:]]} for p in rows}


def room_scale(c: np.ndarray) -> float:
    k = c[:: max(1, len(c) // 600)]
    return float(np.percentile(np.linalg.norm(k[:, None] - k[None], axis=2), 90)) or 1.0


def viewer_cams(c2w: np.ndarray) -> list[list[float]]:
    """[[x, y, z, fx, fy, fz], ...]: where each picture was taken and where it looked."""
    return np.round(np.c_[c2w[:, :3, 3], c2w[:, :3, 2]], 3).tolist()


# ---------- commands -------------------------------------------------------------------------------------------------
def read_model(d: Path) -> tuple[dict, dict]:
    txt = d.with_name(d.name + "_txt")
    txt.mkdir(exist_ok=True)
    subprocess.run(["colmap", "model_converter", "--input_path", d, "--output_path", txt, "--output_type", "TXT"],
                   check=True, capture_output=True, env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    return parse_images((txt / "images.txt").read_text()), parse_cameras((txt / "cameras.txt").read_text())


def cmd_place(work: Path) -> None:
    items = {r["name"]: r for r in json.loads((work / "measured.json").read_text())["items"]}
    models = [d for d in sorted((work / "colmap" / "sfm").iterdir()) if d.is_dir() and not d.name.endswith("_txt")]
    best = max(models, key=lambda d: (d / "images.bin").stat().st_size)
    poses, cams = read_model(best)
    both = [n for n in poses if n in items]
    a = np.array([poses[n][0][:3, 3] for n in both])
    b = np.array([np.array(items[n]["c2w"])[:3, 3] for n in both])
    T, d = align(a, b)
    s = float(np.cbrt(np.linalg.det(T[:3, :3])))
    shift = np.eye(4)
    shift[:3, 3] = -move(T, a).mean(0)                                  # middle of the walk = origin, metres, +y up
    M = shift @ T
    (work / "viewer_frame.json").write_text(json.dumps(M.tolist()))
    n_m, n_w = (sum(n.startswith(p) for n in poses) for p in ("s0m_", "s0w_"))
    t_m, t_w = (sum(r["lens"] == l for r in items.values()) for l in "mw")
    lens = {cid: {**c, "pictures": sum(v[1] == cid for v in poses.values())} for cid, c in cams.items()}
    pair = [(n, "s0w_" + n[4:]) for n in poses if n.startswith("s0m_") and "s0w_" + n[4:] in poses]
    gap = [s * float(np.linalg.norm(poses[m][0][:3, 3] - poses[w][0][:3, 3])) for m, w in pair]
    report = {"model": best.name, "models": len(models), "main": [n_m, t_m], "wide": [n_w, t_w], "scale": s,
              "fit_cm_median": float(np.median(d) * 100), "fit_cm_90": float(np.percentile(d, 90) * 100),
              "lens_gap_cm_median": float(np.median(gap) * 100) if gap else None,
              "cameras": {str(k): {"f": v["params"][0], "k1": v["params"][-1], "pictures": v["pictures"]} for k, v in lens.items()}}
    (work / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    sc = work / "scene"                                                 # the folder gsplat trains from
    shutil.rmtree(sc, ignore_errors=True)
    (sc / "images").mkdir(parents=True)
    for n in poses:
        os.link(work / "frames" / n, sc / "images" / n)
    (sc / "images_2").symlink_to("images")
    shutil.copytree(best, sc / "sparse" / "0")
    print(f"training folder: {len(poses)} pictures")


def visits_of(info: dict) -> list[dict]:
    """The visits a place spec describes, oldest first. A spec with one recording trains from scene/ into result/. A spec
    with "visits" (one per recording, each with its picture prefix) trains each from dates/<id> into results/<id>."""
    if "visits" not in info:
        return [{"id": "v1", "prefix": "s0", "when": info["when"], "note": info["note"], "objects": info["objects"],
                 "data": "scene", "result": "result"}]
    return [{"data": f"dates/{v['id']}", "result": f"results/{v['id']}", **v} for v in sorted(info["visits"], key=lambda v: v["when"])]


def upright(c2w: np.ndarray, up: np.ndarray) -> np.ndarray:
    """The same camera, turned about its view direction so the picture's top is the world's up (OpenCV axes: x right,
    y down, z forward). The phone was held upright, so its sensor pictures are sideways; a render from this is not."""
    z = c2w[:3, 2] / np.linalg.norm(c2w[:3, 2])
    y = -up + (up @ z) * z
    y /= np.linalg.norm(y)
    out = c2w.copy()
    out[:3, 0], out[:3, 1], out[:3, 2] = np.cross(y, z), y, z
    return out


def pick_spots(others: list[np.ndarray], cams: np.ndarray, up: np.ndarray, k: int, near: float, angle: float = 20.0,
               min_seen: int = 3) -> list[int]:
    """Indices of up to k cameras in cams (4x4 camera -> world) that every other visit also filmed well: each other
    visit has at least `min_seen` cameras within `near` that look within `angle` degrees of the same way. Only level
    views that look across the room, from away from its middle toward it, so a spot shows the room and not a bare
    wall. Spread around the room."""
    cos = np.cos(np.radians(angle))
    mid = cams[:, :3, 3].mean(0)

    def flat(v: np.ndarray) -> np.ndarray:                                # without its up-down part
        return v - (v @ up) * up

    def across(c: np.ndarray) -> bool:
        to_mid, f = flat(mid - c[:3, 3]), flat(c[:3, 2])
        d = np.linalg.norm(to_mid)
        return bool(d > near and to_mid @ f > 0.7 * d * np.linalg.norm(f))

    def seen_by(o: np.ndarray, c: np.ndarray) -> int:
        close = np.linalg.norm(o[:, :3, 3] - c[:3, 3], axis=1) < near
        return int((close & (o[:, :3, 2] @ c[:3, 2] > cos)).sum())
    score = np.array([min([seen_by(o, c) for o in others] or [min_seen]) if abs(c[:3, 2] @ up) < 0.4 and across(c) else 0
                      for c in cams])
    ok = np.flatnonzero(score >= min_seen)
    if not len(ok):
        return []
    picks = [int(ok[np.argmax(score[ok])])]                               # the view the other visits covered best

    def gap(i: int) -> float:                     # how different from the views already picked (1 = just far enough)
        c = cams[i]
        return min(np.linalg.norm(cams[j][:3, 3] - c[:3, 3]) / near + 2 * (1 - cams[j][:3, 2] @ c[:3, 2]) for j in picks)
    while len(picks) < k:
        rest = [int(i) for i in ok if i not in picks]
        best = max(rest, key=gap, default=None)
        if best is None or gap(best) < 1:                                 # only near repeats are left
            break
        picks.append(best)
    return picks


def cmd_scene(work: Path, spec: Path) -> None:
    from PIL import Image
    info, M = json.loads(spec.read_text(encoding="utf-8")), np.array(json.loads((work / "viewer_frame.json").read_text()))
    s = np.cbrt(np.linalg.det(M[:3, :3]))

    def view(T: np.ndarray) -> np.ndarray:
        out = M @ T
        out[:3, :3] /= s
        return out
    dates, mains = [], {}
    for v in visits_of(info):
        poses, cams = read_model(work / v["data"] / "sparse" / "0")
        main = sorted(n for n in poses if n.startswith(v["prefix"] + "m_"))
        c2w = np.stack([view(poses[n][0]) for n in main])
        cam = cams[poses[main[0]][1]]
        fov_y = float(np.degrees(2 * np.arctan(cam["w"] / 2 / cam["params"][0])))   # the phone was upright: the sensor's long side is vertical
        stats = json.loads((work / v["result"] / "stats" / f"val_step{info['steps'] - 1}.json").read_text())
        splat = json.loads((work / "viewer_data" / "splats" / f"{v['id']}.splat.json").read_text())
        dates.append({"id": v["id"], "date": v["when"], "note": v["note"], "objects": v["objects"], "fov_y": round(fov_y, 3),
                      "aspect": round(cam["h"] / cam["w"], 5), "n_frames": len(poses), "cameras": viewer_cams(c2w[::2]),
                      "splat": f"splats/{v['id']}.splat", **splat,
                      "quality": {k: round(float(stats[k]), 4) for k in ("psnr", "ssim", "lpips", "num_GS") if k in stats}})
        mains[v["id"]] = (main, c2w)
        print(f"{v['id']}: {len(main)} main + {len(poses) - len(main)} ultra-wide pictures, PSNR {dates[-1]['quality'].get('psnr')}")
    last = dates[-1]                                                    # the newest visit sets the first view and the card
    main, c2w = mains[last["id"]]
    room = room_scale(c2w[:, :3, 3])
    scene = {"place": info["place"], "title": info["title"], "room_scale": round(room, 4),
             "camera": {"fov_y": last["fov_y"], "aspect": last["aspect"]}, "start_view": np.round(c2w[0].reshape(-1), 4).tolist(),
             "dates": dates, "clips": [], "poses": "refined (COLMAP), aligned to the phone's measured positions"}
    data = work / "viewer_data"
    level = [k for k in range(len(main)) if abs(c2w[k, 1, 2]) < 0.35] or list(range(len(main)))
    with Image.open(work / "frames" / main[level[len(level) // 3]]) as im:       # a level view for the start-screen card
        im.convert("RGB").rotate(-90, expand=True).resize((640, round(640 * im.width / im.height))).save(data / "thumb.jpg", quality=82)
    scene["thumb"] = "thumb.jpg"
    (data / "scene.json").write_text(json.dumps(scene, indent=1))
    q = lambda t: "'" + t.replace("\\", "\\\\").replace("'", "\\'") + "'"

    def capture(d: dict) -> str:
        y, mo, dd, h, mi = (int(x) for x in d["date"].replace("T", "-").replace(":", "-").split("-"))
        return f"capture({q(d['id'])}, {q(info['place'])}, date({y},{mo},{dd},{h},{mi}))."
    (data / "facts.pl").write_text("\n".join(
        ["% Generated by scout/finish.py. Do not edit by hand.",
         ":- discontiguous place/2, capture/3, seen/2, clip/5, clip_tag/2, clip_person/2.",
         ":- dynamic clip/5, clip_tag/2, clip_person/2.",
         f"place({q(info['place'])}, \"{info['title']}\").", *[capture(d) for d in dates],
         *[f"seen({q(d['id'])}, {q(o)})." for d in dates for o in d["objects"]]]) + "\n")
    print(f"scene.json: {len(dates)} visit(s), {scene['room_scale']} m across")


def cmd_split(work: Path, spec: Path) -> None:
    """One training folder per visit: dates/<id> keeps only that visit's pictures, in the shared reconstruction."""
    visits = [v for v in visits_of(json.loads(spec.read_text(encoding="utf-8"))) if v["data"] != "scene"]
    if not visits:
        print("one visit: the training folder is scene/")
        return
    images = work / "scene" / "images"
    model = work / "scene" / "sparse" / "0"
    names = sorted(p.name for p in images.iterdir() if p.suffix.lower() == ".jpg")
    for v in visits:
        mine = [n for n in names if n.startswith(v["prefix"])]
        if not mine:
            raise SystemExit(f"{v['id']}: no pictures with prefix {v['prefix']}")
        d = work / v["data"]
        shutil.rmtree(d, ignore_errors=True)
        (d / "images").mkdir(parents=True)
        for n in mine:
            os.link(images / n, d / "images" / n)
        (d / "images_2").symlink_to("images")
        (d / "delete.txt").write_text("".join(n + "\n" for n in names if n not in set(mine)))
        (d / "sparse" / "0").mkdir(parents=True)
        subprocess.run(["colmap", "image_deleter", "--input_path", str(model), "--output_path", str(d / "sparse" / "0"),
                        "--image_names_path", str(d / "delete.txt")], check=True,
                       env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
        print(f"{v['id']}: {len(mine)} pictures")


def cmd_spots(work: Path, spec: Path, out: Path, k: int = 4) -> None:
    """Spots for memories/tools/timelapse.py: views every visit filmed, as cameras in the shared COLMAP frame."""
    vs = visits_of(json.loads(spec.read_text(encoding="utf-8")))
    M = np.array(json.loads((work / "viewer_frame.json").read_text()))
    up = np.linalg.solve(M[:3, :3], [0.0, 1.0, 0.0])                     # the viewer's up (+y), in the COLMAP frame
    up /= np.linalg.norm(up)
    cams, names = [], []
    for v in vs:
        poses, _ = read_model(work / v["data"] / "sparse" / "0")
        names.append(sorted(n for n in poses if n.startswith(v["prefix"] + "m_")))
        cams.append(np.stack([poses[n][0] for n in names[-1]]))
    room = room_scale(cams[-1][:, :3, 3])
    picks = pick_spots(cams[:-1], cams[-1], up, k, near=0.08 * room)
    out.write_text(json.dumps({"room": room, "spots": [{"c2w": upright(cams[-1][i], up).tolist(), "picture": names[-1][i]}
                                                       for i in picks]}, indent=1))
    print(f"{len(picks)} spots that every visit filmed well (room {room:.2f} model units across): "
          f"{', '.join(names[-1][i] for i in picks)}")


if __name__ == "__main__":
    if sys.argv[1] == "place":
        cmd_place(Path(sys.argv[2]))
    elif sys.argv[1] == "split":
        cmd_split(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "spots":
        cmd_spots(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        cmd_scene(Path(sys.argv[2]), Path(sys.argv[3]))
