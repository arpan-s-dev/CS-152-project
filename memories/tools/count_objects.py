"""Count the large objects in two visits of a place, each object once, and say what differs.

Input: the renders of render_views.py (same cameras for every visit, with depth) and the boxes of detect_frames.py
run on those renders. Each box is placed in 3D with the render's own depth, boxes of one label that land close
together merge into one object (so a chair seen in ten views counts once), and the visits are compared.

Usage (from the project folder, any Python with numpy and Pillow):
  python memories/tools/count_objects.py <renders dir> <detections.jsonl> <out dir> [--min-views 2] [--radius 0.05]

Writes <out dir>/objects.json (objects, counts per visit, differences) and <out dir>/boxes/<render>.jpg with every kept
box drawn and numbered by the 3D object it joined, for checking by eye."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from memories.objects import LARGE, Detection, compare, counts, group, is_large, place_on_depth  # noqa: E402

COLORS = [(242, 160, 50), (60, 110, 230), (40, 170, 110), (220, 70, 110), (140, 110, 230), (30, 160, 180)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("renders", type=Path)
    ap.add_argument("detections", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--min-views", type=int, default=2, help="an object must be found in this many views")
    ap.add_argument("--radius", type=float, default=0.05, help="boxes closer than this (in rooms) merge")
    ap.add_argument("--min-frac", type=float, default=0.02, help="ignore boxes smaller than this share of the image")
    ap.add_argument("--near-pct", type=float, default=None,
                    help="place each box at this low depth percentile (its nearest surface), not the median")
    ap.add_argument("--shrink", type=float, default=0.5, help="share of the box edges left out when reading depth")
    a = ap.parse_args()

    meta = json.loads((a.renders / "views.json").read_text())
    W, H, focal, room = meta["width"], meta["height"], meta["focal"], meta["room"]
    c2w = {v["k"]: np.array(v["c2w"]) for v in meta["views"]}
    radius = a.radius * room

    dets: list[tuple[str, int, Detection]] = []
    for line in a.detections.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        visit, k = o["frame"].rsplit(".", 1)[0].rsplit("_", 1)
        det = Detection(o["frame"], o["label"], float(o["score"]), tuple(o["box"]))
        if det.label in LARGE and is_large(det.box, W, H, a.min_frac):
            dets.append((visit, int(k), det))

    placed, used = [], []
    depth_cache: dict[str, np.ndarray] = {}
    for visit, k, det in dets:
        name = det.frame.rsplit(".", 1)[0]
        depth = depth_cache.setdefault(name, np.load(a.renders / f"{name}.npy"))
        p = place_on_depth(det, visit, depth, c2w[k], focal, shrink=a.shrink, near_pct=a.near_pct)
        if p is not None:
            placed.append(p)
            used.append((visit, k, det, p))
    things = group(placed, radius, min_frames=a.min_views)

    # which 3D object each kept box belongs to (nearest object of its label in its visit, within the radius)
    ids = {}
    for n, t in enumerate(things):
        ids.setdefault((t.visit, t.label), []).append((n, t))
    boxes_of: dict[str, list] = {}
    for visit, k, det, p in used:
        near = [(np.linalg.norm(t.xyz - p.xyz), n) for n, t in ids.get((visit, det.label), [])]
        near = [x for x in near if x[0] < radius]
        if near:
            boxes_of.setdefault(det.frame, []).append((min(near)[1], det))

    cams = np.stack(list(c2w.values()))
    visits = meta["visits"]
    diffs = [{"before": b, "after": c,
              "events": compare([t for t in things if t.visit == b], [t for t in things if t.visit == c],
                                cams, cams, radius, reach=0.6 * room, min_seen=1)}
             for b, c in zip(visits, visits[1:])]
    report = {"room": room, "radius": radius, "min_views": a.min_views, "near_pct": a.near_pct, "shrink": a.shrink,
              "labels": LARGE,
              "boxes_kept": len(used), "counts": counts(things),
              "objects": [{"id": n, "visit": t.visit, "label": t.label, "xyz": t.xyz.round(3).tolist(),
                           "views": t.frames, "score": round(t.score, 3)} for n, t in enumerate(things)],
              "differences": diffs}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "objects.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    (a.out / "boxes").mkdir(exist_ok=True)                 # every render, with its kept boxes and object numbers
    for frame in sorted({d.frame for _, _, d in dets}):
        im = Image.open(a.renders / frame).convert("RGB")
        dr = ImageDraw.Draw(im)
        for n, det in boxes_of.get(frame, []):
            col = COLORS[n % len(COLORS)]
            dr.rectangle(det.box, outline=col, width=4)
            dr.text((det.box[0] + 6, det.box[1] + 4), f"#{n} {det.label}", fill=col)
        im.save(a.out / "boxes" / f"{frame.rsplit('.', 1)[0]}.jpg", quality=85)
    print(json.dumps(report["counts"]), f"| {len(things)} objects from {len(used)} boxes", flush=True)
    for d in diffs:
        print(d["before"], "->", d["after"], [(e["kind"], e["label"]) for e in d["events"]])


if __name__ == "__main__":
    main()
