"""Choosing which video frames to keep. Pure functions over (index, sharpness) streams - no files, no state.

Keyframe rule: split the video into windows of 1/target_fps seconds and keep the sharpest frame of each window.
Works on a lazy stream (an iterator), so memory stays flat however long the video is."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from typing import Iterable, Iterator

import numpy as np


@dataclass(frozen=True)
class FrameRef:
    name: str        # file name in the shared frames folder, e.g. d02_00017.jpg
    capture: str     # capture id
    index: int       # frame number inside the source video
    time: float      # seconds into the source video
    walk: str = ""   # which of the visit's videos ("" when it has only one)


def walk_key(f: FrameRef) -> str:
    """One COLMAP camera (lens) per walk: 'v1' for a visit with one video, 'v4/wide' for one walk of several."""
    return f"{f.capture}/{f.walk}" if f.walk else f.capture


def sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian: blurry frames have few edges, so a low value."""
    g = gray.astype(np.float32)
    lap = g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1]
    return float(lap.var())


def window_of(index: int, src_fps: float, target_fps: float) -> int:
    return int(index * target_fps / src_fps)


def pick_sharpest(scored: Iterable[tuple[int, float]], src_fps: float, target_fps: float) -> Iterator[int]:
    """(frame index, sharpness) stream, in index order -> indices of the sharpest frame per window (lazy)."""
    for _, group in groupby(scored, key=lambda s: window_of(s[0], src_fps, target_fps)):
        yield max(group, key=lambda s: (s[1], -s[0]))[0]      # ties -> earliest frame, so the result is deterministic


def frame_name(capture_order: int, k: int, walk: int | None = None) -> str:
    """Names sort by date first, then by walk, then by time - DA3-Streaming reads frames in sorted-name order.
    d03_00017.jpg for a visit with one video, d03b_00017.jpg for the second video of a visit that has several."""
    return f"d{capture_order:02d}{'' if walk is None else chr(ord('a') + walk)}_{k:05d}.jpg"


def frame_refs(capture_order: int, capture_id: str, indices: Iterable[int], src_fps: float,
               walk: int | None = None, walk_id: str = "") -> tuple[FrameRef, ...]:
    return tuple(FrameRef(frame_name(capture_order, k, walk), capture_id, i, i / src_fps, walk_id)
                 for k, i in enumerate(indices))


def display_size(stream: dict, long_side: int) -> tuple[int, int]:
    """ffprobe video stream -> (width, height) as displayed (phone rotation applied), long side capped, even numbers."""
    w, h = int(stream["width"]), int(stream["height"])
    rot = abs(int(float(next((s.get("rotation", 0) for s in stream.get("side_data_list", []) if "rotation" in s),
                             stream.get("tags", {}).get("rotate", 0)))))
    if rot % 180 == 90:
        w, h = h, w
    s = min(1.0, long_side / max(w, h))
    return (int(round(w * s / 2)) * 2, int(round(h * s / 2)) * 2)


def fps_of(stream: dict) -> float:
    num, den = stream.get("avg_frame_rate", "0/1").split("/")
    return float(num) / float(den) if float(den) else 30.0
