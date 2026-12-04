"""Build the viewer's scene.json - a pure function from pipeline results to plain data."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .frames import FrameRef, walk_key
from .geometry import centers, forwards, nearest_index
from .model import Clip, Manifest, stamp


def r(x: np.ndarray | float, n: int = 4) -> list | float:
    return np.round(np.asarray(x, dtype=np.float64), n).tolist()


def clip_anchor(clip: Clip, frames: Sequence[FrameRef], poses: Mapping[str, np.ndarray]) -> np.ndarray:
    """A walk-through clip is anchored where the camera was at the middle of the clip (nearest keyframe)."""
    mine = [f for f in frames if f.capture == clip.capture and f.name in poses and (not clip.walk or f.walk == clip.walk)]
    mid = (clip.start + (clip.end if clip.end is not None else clip.start)) / 2
    f = mine[nearest_index([x.time for x in mine], mid)]
    return poses[f.name]


def best_view(cams: np.ndarray, room: float, half_angle_deg: float = 25.0) -> int:
    """The camera that sees the most of what the visit filmed (same rule as the viewer's start view, state.bestView):
    each frame 'looked at' the point half a room ahead of it; count how many of those points each frame sees.
    cams: (N, 6) positions + viewing directions. -1 when there are none."""
    if len(cams) == 0:
        return -1
    p, f = cams[:, :3], cams[:, 3:] / np.linalg.norm(cams[:, 3:], axis=1, keepdims=True)
    d = (p + 0.5 * room * f)[None, :, :] - p[:, None, :]                   # from camera i to target j
    n = np.linalg.norm(d, axis=2)
    cos = np.einsum("ijk,ik->ij", d, f) / np.maximum(n, 1e-9)
    sees = ((cos >= np.cos(np.radians(half_angle_deg))) & (n > 1e-9) & (n <= 1.5 * room)).sum(1)
    inlier = np.linalg.norm(p - np.median(p, axis=0), axis=1) <= room     # mis-placed frames never win
    level = inlier & (np.abs(f[:, 1]) < 0.35)          # held level: a view of the floor is a poor first picture
    return int(np.argmax(np.where(level if level.any() else inlier, sees, -1)))


def overview_frame(names: Sequence[str], poses: Mapping[str, np.ndarray], xyz: np.ndarray, seen: np.ndarray,
                   image: np.ndarray, room: float) -> str | None:
    """The frame that looks across the room best: held level, tracking many 3D points, and far ones (a close-up of
    a wall also tracks many points). xyz: (P, 3) points; seen[k] = point index, image[k] = frame index of sighting k."""
    if not len(names):
        return None
    P = np.stack([poses[n] for n in names])
    c, f = centers(P), forwards(P)
    depth = np.einsum("ij,ij->i", xyz[seen] - c[image], f[image])
    n = np.bincount(image, minlength=len(names))
    far = np.array([np.median(depth[image == k]) if n[k] >= 30 else 0.0 for k in range(len(names))])
    near = np.array([np.percentile(depth[image == k], 10) if n[k] >= 30 else 0.0 for k in range(len(names))])
    level = np.abs(f[:, 1]) < 0.25
    score = np.where(level, np.sqrt(n) * np.minimum(far / room, 1.5) * np.minimum(near / room + 0.1, 0.6), -1.0)
    return names[int(np.argmax(score))]


def thumb_frame(m: Manifest, frames: Sequence[FrameRef], poses: Mapping[str, np.ndarray], room: float) -> str | None:
    """The keyframe the viewer opens on (first visit, best view): the picture for this place's start-screen card."""
    names = [f.name for f in frames if f.capture == m.captures[0].id and f.name in poses][::2]   # = scene cameras
    if not names:
        return None
    P = np.stack([poses[n] for n in names])
    k = best_view(np.round(np.c_[centers(P), forwards(P)], 3), round(room, 4))
    return names[k] if k >= 0 else None


def scene_dict(m: Manifest, frames: Sequence[FrameRef], poses: Mapping[str, np.ndarray], room: float,
               fovs: Mapping[str, tuple[float, float]], files: Mapping[str, Mapping[str, object]],
               clip_files: Mapping[str, Mapping[str, object]],
               anchors: Mapping[str, Mapping[str, object]] | None = None) -> dict:
    """poses: frame name -> camera->world in the viewer frame (OpenCV camera axes).
    fovs[walk key] = (vertical fov in degrees, aspect) of that walk's lens ('v1', or 'v4/wide' for one of several).
    files[capture] = {"splat": url|None, "points": url|None, "n_points": int, "quality": {...}}.
    anchors[clip] = {"c2w": 4x4 (viewer frame), "fov_y": deg} for separately filmed clips that were placed."""
    anchors = anchors or {}

    def lens(c, wid: str = "") -> tuple[float, float]:
        w = wid or c.walks[0].id
        return fovs[f"{c.id}/{w}" if w else c.id]

    def date_entry(c) -> dict:
        mine = [f for f in frames if f.capture == c.id and f.name in poses]
        names = [f.name for f in mine]
        P = np.stack([poses[n] for n in names]) if names else np.zeros((0, 4, 4))
        return {"id": c.id, "date": stamp(c.when), "note": c.note, "objects": list(c.objects),
                "fov_y": round(lens(c)[0], 3), "aspect": round(lens(c)[1], 5), "n_frames": len(names),
                **({"cam_fov": [round(fovs[walk_key(f)][0], 2) for f in mine[::2]],
                    "cam_walk": [[w.id for w in c.walks].index(f.walk) for f in mine[::2]]}
                   if len(c.walks) > 1 else {}),
                "cameras": r(np.c_[centers(P), forwards(P)][::2], 3) if names else [],
                **files.get(c.id, {})}

    def clip_entry(c: Clip) -> dict:
        if c.video:                                   # filmed separately: placed by registration (or not at all)
            a = anchors.get(c.id)
            c2w = r(np.asarray(a["c2w"]).reshape(-1)) if a else None
            fov = round(float(a["fov_y"]), 3) if a else lens(m.capture(c.capture))[0]
        else:
            c2w, fov = r(clip_anchor(c, frames, poses).reshape(-1)), lens(m.capture(c.capture), c.walk)[0]
        return {"id": c.id, "capture": c.capture, "date": stamp(m.capture(c.capture).when), "title": c.title,
                "people": list(c.people), "tags": list(c.tags), "start": c.start, "end": c.end,
                "separate_video": bool(c.video), "c2w": c2w, "fov_y": round(fov, 3), **clip_files.get(c.id, {})}

    first = next((f.name for f in frames if f.name in poses), None)
    f0 = lens(m.captures[0])
    return {"place": m.place, "title": m.title, "room_scale": round(room, 4),
            "camera": {"fov_y": round(f0[0], 3), "aspect": round(f0[1], 5)},
            "start_view": r(poses[first].reshape(-1)) if first else None,
            "dates": [date_entry(c) for c in m.captures],
            "clips": [clip_entry(c) for c in m.clips]}
