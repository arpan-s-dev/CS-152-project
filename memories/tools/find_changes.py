"""Place detector boxes in 3D and compare visits.

A line of detections is one box from memories/tools/detect_frames.py. The 3D maths is memories/objects.py.
This file only reads the COLMAP text model and writes the report.

Usage (from the project folder, any Python with numpy):
  python memories/tools/find_changes.py <final_txt> <detections.jsonl> <out.json> --visit v1=d00 --visit v2=d01

--visit is visit id, then the start of that visit's frame names. Visits are compared in the order given.
Without --visit, a frame's visit is the text before the first underscore (d00_00001.jpg -> d00).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from memories.colmap_io import parse_cameras, parse_image_cameras, parse_image_ids, parse_images, parse_points  # noqa: E402
from memories.objects import Detection, compare, group, labels_per_visit, place  # noqa: E402


def read_detections(path: Path) -> list[Detection]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        out.append(Detection(o["frame"], o["label"], float(o["score"]), tuple(float(v) for v in o["box"])))
    return out


def points_by_frame(points, id_to_name: dict[int, str]) -> dict[str, np.ndarray]:
    """frame name -> xyz of the COLMAP points that frame sees."""
    acc: dict[str, list] = {n: [] for n in id_to_name.values()}
    for xyz, _, ids in points:
        for i in ids:
            name = id_to_name.get(i)
            if name is not None:
                acc[name].append(xyz)
    return {n: np.asarray(v, float).reshape(-1, 3) for n, v in acc.items()}


def room_scale(c2w: dict[str, np.ndarray]) -> float:
    c = np.stack([T[:3, 3] for T in c2w.values()])
    k = c[:: max(1, len(c) // 600)]
    return float(np.percentile(np.linalg.norm(k[:, None] - k[None], axis=2), 90)) or 1.0


def visit_lookup(pairs: list[tuple[str, str]]):
    """(visit, name prefix) -> a function from frame name to visit. Longest prefix wins."""
    ordered = sorted(pairs, key=lambda vp: -len(vp[1]))

    def of(name: str) -> str | None:
        for visit, prefix in ordered:
            if name.startswith(prefix):
                return visit
        return name.split("_")[0] if not pairs else None
    return of


def assemble(detections: list[Detection], c2w: dict[str, np.ndarray], cam_of: dict[str, object],
             seen: dict[str, np.ndarray], visit_of, visits: list[str], radius: float, reach: float) -> dict:
    """The report: one object list, labels per visit, and a change list for each step along `visits`."""
    placed = []
    for det in detections:
        visit = visit_of(det.frame)
        if visit is None or det.frame not in c2w:
            continue
        xyz = seen.get(det.frame, np.zeros((0, 3)))
        hit = place(det, visit, c2w[det.frame], cam_of[det.frame], xyz)
        if hit is not None:
            placed.append(hit)
    things = group(placed, radius)
    cams = {}
    for name, T in c2w.items():
        visit = visit_of(name)
        if visit is not None:
            cams.setdefault(visit, []).append(T)
    cam_m = {v: np.stack(ts) if ts else np.zeros((0, 4, 4)) for v, ts in cams.items()}
    empty = np.zeros((0, 4, 4))
    changes = []
    for a, b in zip(visits, visits[1:]):
        events = compare([t for t in things if t.visit == a], [t for t in things if t.visit == b],
                         cam_m.get(a, empty), cam_m.get(b, empty), radius, reach)
        changes.append({"before": a, "after": b, "events": events})
    return {
        "radius": radius,
        "reach": reach,
        "labels": labels_per_visit(things),
        "things": [{"visit": t.visit, "label": t.label, "xyz": t.xyz.round(3).tolist(),
                    "frames": t.frames, "score": round(t.score, 3)} for t in things],
        "changes": changes,
    }


def from_model(model: Path, detections: list[Detection], pairs: list[tuple[str, str]],
               radius: float | None = None, reach: float | None = None) -> dict:
    cams = parse_cameras((model / "cameras.txt").read_text(encoding="utf-8"))
    c2w = parse_images((model / "images.txt").read_text(encoding="utf-8"))
    cam_ids = parse_image_cameras((model / "images.txt").read_text(encoding="utf-8"))
    points = parse_points((model / "points3D.txt").read_text(encoding="utf-8")) if (model / "points3D.txt").exists() else []
    seen = points_by_frame(points, parse_image_ids((model / "images.txt").read_text(encoding="utf-8")))
    of = visit_lookup(pairs)
    visits = [v for v, _ in pairs] or sorted({of(n) for n in c2w if of(n)})
    scale = room_scale(c2w) if c2w else 1.0
    radius = 0.04 * scale if radius is None else radius
    reach = 0.35 * scale if reach is None else reach
    return assemble(detections, c2w, {n: cams[i] for n, i in cam_ids.items()}, seen, of, visits, radius, reach)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path, help="COLMAP text model (cameras.txt, images.txt, points3D.txt)")
    ap.add_argument("detections", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--visit", action="append", default=[], metavar="ID=PREFIX")
    ap.add_argument("--radius", type=float, default=None)
    ap.add_argument("--reach", type=float, default=None)
    a = ap.parse_args()
    pairs = []
    for item in a.visit:
        visit, prefix = item.split("=", 1)
        pairs.append((visit, prefix))
    report = from_model(a.model, read_detections(a.detections), pairs, a.radius, a.reach)
    a.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    n = sum(len(c["events"]) for c in report["changes"])
    print(f"{len(report['things'])} objects, {n} changes -> {a.out}")


if __name__ == "__main__":
    main()
