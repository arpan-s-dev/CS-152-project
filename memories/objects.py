"""Objects found by a vision model in each visit's frames, placed in 3D, and compared across visits.

A detector (memories/tools/detect_frames.py) gives boxes with labels in the phone frames. Each box is placed in 3D
with the camera's known pose and the depth of the COLMAP points inside it. Boxes of one label that land close together
in one visit become one object. Two visits are then compared spot by spot: an object is "missing" only if the later
visit actually filmed that spot, and "appeared" only if the earlier one did. A spot nobody filmed is never a change.
Pure numpy; the files are read and written in memories/tools/find_changes.py."""
from __future__ import annotations

import math
from typing import NamedTuple, Sequence

import numpy as np

from .colmap_io import Camera


class Detection(NamedTuple):
    frame: str
    label: str
    score: float
    box: tuple[float, float, float, float]      # x0, y0, x1, y1 in pixels of the frame


class Placed(NamedTuple):
    visit: str
    label: str
    score: float
    xyz: np.ndarray
    frame: str


class Thing(NamedTuple):
    visit: str
    label: str
    xyz: np.ndarray
    frames: int                                  # how many frames saw it (more = more trustworthy)
    score: float                                 # mean detector score


def intrinsics(cam: Camera) -> tuple[float, float, float, float]:
    """(focal, cx, cy, k1) for the COLMAP camera models this project writes."""
    p = cam.params
    if cam.model in ("SIMPLE_PINHOLE",):
        return p[0], p[1], p[2], 0.0
    if cam.model in ("SIMPLE_RADIAL", "RADIAL"):
        return p[0], p[1], p[2], p[3]
    if cam.model in ("PINHOLE", "OPENCV"):
        return (p[0] + p[1]) / 2, p[2], p[3], p[4] if cam.model == "OPENCV" else 0.0
    raise ValueError(f"unsupported camera model {cam.model}")


def project(xyz: np.ndarray, c2w: np.ndarray, cam: Camera) -> tuple[np.ndarray, np.ndarray]:
    """World points -> pixel coordinates and depth along the camera's viewing axis (OpenCV axes)."""
    f, cx, cy, k = intrinsics(cam)
    w2c = np.linalg.inv(c2w)
    pc = xyz @ w2c[:3, :3].T + w2c[:3, 3]
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x, y = pc[:, 0] / z, pc[:, 1] / z
    d = 1 + k * (x * x + y * y)
    return np.c_[f * x * d + cx, f * y * d + cy], z


def box_depth(uv: np.ndarray, z: np.ndarray, box: Sequence[float], shrink: float = 0.25,
              min_points: int = 3) -> float | None:
    """Median depth of the points that fall in the middle part of the box (its edges often show the background)."""
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * shrink / 2, (y1 - y0) * shrink / 2
    inside = (uv[:, 0] >= x0 + dx) & (uv[:, 0] <= x1 - dx) & (uv[:, 1] >= y0 + dy) & (uv[:, 1] <= y1 - dy) & (z > 0)
    return float(np.median(z[inside])) if inside.sum() >= min_points else None


def back_project(u: float, v: float, depth: float, c2w: np.ndarray, cam: Camera) -> np.ndarray:
    """The world point at pixel (u, v) and the given depth (lens distortion ignored at the box centre)."""
    f, cx, cy, _ = intrinsics(cam)
    pc = np.array([(u - cx) / f * depth, (v - cy) / f * depth, depth])
    return c2w[:3, :3] @ pc + c2w[:3, 3]


def place(det: Detection, visit: str, c2w: np.ndarray, cam: Camera, seen_xyz: np.ndarray) -> Placed | None:
    """Put one detection in 3D, using the COLMAP points this frame sees. None when the box holds too few points."""
    if len(seen_xyz) == 0:
        return None
    uv, z = project(seen_xyz, c2w, cam)
    depth = box_depth(uv, z, det.box)
    if depth is None:
        return None
    x0, y0, x1, y1 = det.box
    return Placed(visit, det.label, det.score, back_project((x0 + x1) / 2, (y0 + y1) / 2, depth, c2w, cam), det.frame)


def group(placed: Sequence[Placed], radius: float, min_frames: int = 3) -> list[Thing]:
    """Detections of one label in one visit that land within `radius` of each other become one object.
    Objects seen in fewer than `min_frames` frames are dropped as noise."""
    out: list[Thing] = []
    by_key: dict[tuple[str, str], list[Placed]] = {}
    for p in sorted(placed, key=lambda p: -p.score):
        by_key.setdefault((p.visit, p.label), []).append(p)
    for (visit, label), ps in by_key.items():
        clusters: list[list[Placed]] = []
        for p in ps:
            best = min(clusters, key=lambda c: np.linalg.norm(np.mean([q.xyz for q in c], 0) - p.xyz), default=None)
            if best is not None and np.linalg.norm(np.mean([q.xyz for q in best], 0) - p.xyz) < radius:
                best.append(p)
            else:
                clusters.append([p])
        for c in clusters:
            frames = len({q.frame for q in c})
            if frames >= min_frames:
                out.append(Thing(visit, label, np.median([q.xyz for q in c], 0), frames, float(np.mean([q.score for q in c]))))
    return out


def seen_from(xyz: np.ndarray, cams: np.ndarray, half_angle_deg: float, reach: float) -> int:
    """How many cameras (N x 4 x 4 camera->world) look at the point from within `reach`. Occlusion is ignored."""
    if len(cams) == 0:
        return 0
    d = xyz - cams[:, :3, 3]
    dist = np.linalg.norm(d, axis=1)
    cos = math.cos(math.radians(half_angle_deg))
    return int(((dist < reach) & (dist > 1e-9) & ((d * cams[:, :3, 2]).sum(1) >= cos * dist)).sum())


def compare(before: Sequence[Thing], after: Sequence[Thing], before_cams: np.ndarray, after_cams: np.ndarray,
            radius: float, reach: float, half_angle_deg: float = 30.0, min_seen: int = 3) -> list[dict]:
    """What changed between two visits, spot by spot. Each event: {"kind", "label", "xyz", "frames"}.
    missing:  in `before`, the later visit filmed that spot, and nothing with that label is there now.
    appeared: in `after`, the earlier visit filmed that spot, and nothing with that label was there.
    A spot the other visit did not film gives no event (it is unknown, not changed)."""
    def near(t: Thing, others: Sequence[Thing]) -> bool:
        return any(o.label == t.label and np.linalg.norm(o.xyz - t.xyz) < radius for o in others)
    events = []
    for t in before:
        if not near(t, after) and seen_from(t.xyz, after_cams, half_angle_deg, reach) >= min_seen:
            events.append({"kind": "missing", "label": t.label, "xyz": t.xyz.round(3).tolist(), "frames": t.frames})
    for t in after:
        if not near(t, before) and seen_from(t.xyz, before_cams, half_angle_deg, reach) >= min_seen:
            events.append({"kind": "appeared", "label": t.label, "xyz": t.xyz.round(3).tolist(), "frames": t.frames})
    return events


def labels_per_visit(things: Sequence[Thing]) -> dict[str, list[str]]:
    """The labels found in each visit (the automatic version of a manifest's hand-written `objects`)."""
    out: dict[str, set[str]] = {}
    for t in things:
        out.setdefault(t.visit, set()).add(t.label)
    return {v: sorted(ls) for v, ls in out.items()}


def score_labels(found: dict[str, list[str]], hand: dict[str, list[str]], same: dict[str, str]) -> dict:
    """Compare automatic labels with hand labels. `same` maps a detector label to the hand label it stands for;
    hand labels with no detector equivalent (like "dark outside") are not counted."""
    tp = fp = fn = 0
    covered = set(same.values())
    for v in hand:
        auto = {same[l] for l in found.get(v, []) if l in same}
        truth = {h for h in hand[v] if h in covered}
        tp, fp, fn = tp + len(auto & truth), fp + len(auto - truth), fn + len(truth - auto)
    return {"found_right": tp, "found_wrong": fp, "missed": fn,
            "precision": round(tp / (tp + fp), 2) if tp + fp else None,
            "recall": round(tp / (tp + fn), 2) if tp + fn else None}


# ---------- objects in renders: same views for two visits, depth from the render itself ------------------------------
# Only large things: they are what a person notices when a room changes, and small ones are rarely detected reliably.
LARGE = ["chair", "table", "sofa", "refrigerator", "vending machine", "trash can", "coat rack", "bulletin board",
         "microwave", "counter"]


def is_large(box: Sequence[float], width: int, height: int, min_frac: float = 0.02) -> bool:
    """True when the box covers at least `min_frac` of the image (small objects are left out)."""
    x0, y0, x1, y1 = box
    return (x1 - x0) * (y1 - y0) >= min_frac * width * height


def place_on_depth(det: Detection, visit: str, depth: np.ndarray, c2w: np.ndarray, focal: float,
                   shrink: float = 0.5, near_pct: float | None = None) -> Placed | None:
    """Put a detection in 3D with the render's own depth map: the median depth of the middle of the box.
    With near_pct, use that low percentile of the depths instead: the object is the nearest thing in its box. This
    matters for see-through objects (a chair's back and legs), whose middle mostly shows the wall behind them.
    The camera is a pinhole with its centre in the middle of the image (as the renders are made)."""
    h, w = depth.shape
    x0, y0, x1, y1 = det.box
    dx, dy = (x1 - x0) * shrink / 2, (y1 - y0) * shrink / 2
    patch = depth[int(max(0, y0 + dy)):int(min(h, y1 - dy)) + 1, int(max(0, x0 + dx)):int(min(w, x1 - dx)) + 1]
    good = patch[np.isfinite(patch) & (patch > 0)]
    if good.size < 5:
        return None
    z = float(np.median(good)) if near_pct is None else float(np.percentile(good, near_pct))
    u, v = (x0 + x1) / 2, (y0 + y1) / 2
    pc = np.array([(u - w / 2) / focal * z, (v - h / 2) / focal * z, z])
    return Placed(visit, det.label, det.score, c2w[:3, :3] @ pc + c2w[:3, 3], det.frame)


def counts(things: Sequence[Thing]) -> dict[str, dict[str, int]]:
    """How many distinct objects of each label each visit has (after merging boxes in 3D)."""
    out: dict[str, dict[str, int]] = {}
    for t in things:
        out.setdefault(t.visit, {}).setdefault(t.label, 0)
        out[t.visit][t.label] += 1
    return {v: dict(sorted(c.items())) for v, c in out.items()}


def precision_recall(true_pos: int, false_pos: int, missed: int) -> dict:
    """Detector accuracy from a hand check: precision = right / all found, recall = right / all that are there."""
    found, there = true_pos + false_pos, true_pos + missed
    return {"right": true_pos, "wrong": false_pos, "missed": missed,
            "precision": round(true_pos / found, 2) if found else None,
            "recall": round(true_pos / there, 2) if there else None}


def _phrase(label: str, n: int) -> str:
    word = label if n == 1 or label.endswith("s") else f"{label}s"
    return f"{n} {word}"


def change_summary(differences: Sequence[dict]) -> list[dict]:
    """Short lines for each step the 3D count reported. Same label and kind are one line."""
    steps = []
    for d in differences:
        tallies: dict[tuple[str, str], int] = {}
        for e in d.get("events", []):
            key = (e["kind"], e["label"])
            tallies[key] = tallies.get(key, 0) + 1
        lines = []
        for (kind, label), n in tallies.items():
            phrase = _phrase(label, n)
            if kind == "appeared":
                lines.append(f"{phrase} appeared")
            else:
                lines.append(f"{phrase} {'is' if n == 1 else 'are'} missing")
        steps.append({"before": d["before"], "after": d["after"], "lines": lines})
    return steps
