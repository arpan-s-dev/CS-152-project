"""Read and write COLMAP *text* models as pure string <-> data functions."""
from __future__ import annotations

from typing import Iterable, NamedTuple

import numpy as np

from .geometry import quat_to_rot, rot_to_quat


class Camera(NamedTuple):
    id: int
    model: str
    width: int
    height: int
    params: tuple[float, ...]


def _rows(text: str) -> list[str]:
    return [l for l in text.splitlines() if l.strip() and not l.startswith("#")]


def parse_cameras(text: str) -> dict[int, Camera]:
    def one(l: str) -> Camera:
        p = l.split()
        return Camera(int(p[0]), p[1], int(p[2]), int(p[3]), tuple(float(v) for v in p[4:]))
    return {c.id: c for c in map(one, _rows(text))}


def parse_images(text: str) -> dict[str, np.ndarray]:
    """images.txt -> {image name: 4x4 camera->world}. Each image is two lines; the second (2D points) may be empty,
    so we keep only lines that look like image headers (10 fields, last one a file name)."""
    def one(p: list[str]) -> tuple[str, np.ndarray]:
        w2c = np.eye(4)
        w2c[:3, :3] = quat_to_rot([float(v) for v in p[1:5]])
        w2c[:3, 3] = [float(v) for v in p[5:8]]
        return p[9], np.linalg.inv(w2c)
    lines = [l for l in text.splitlines() if not l.startswith("#")]
    heads = [l.split() for l in lines[0::2] if len(l.split()) == 10]
    return dict(map(one, heads))


def parse_image_cameras(text: str) -> dict[str, int]:
    """images.txt -> {image name: camera id}."""
    lines = [l for l in text.splitlines() if not l.startswith("#")]
    return {p[9]: int(p[8]) for p in (l.split() for l in lines[0::2]) if len(p) == 10}


def parse_image_ids(text: str) -> dict[int, str]:
    """images.txt -> {image id: name}."""
    lines = [l for l in text.splitlines() if not l.startswith("#")]
    return {int(p[0]): p[9] for p in (l.split() for l in lines[0::2]) if len(p) == 10}


def parse_points(text: str) -> list[tuple[tuple[float, ...], tuple[int, ...], frozenset[int]]]:
    """points3D.txt -> [(xyz, rgb, ids of the images that see the point)]."""
    def one(l: str):
        p = l.split()
        return tuple(map(float, p[1:4])), tuple(map(int, p[4:7])), frozenset(map(int, p[8::2]))
    return [one(l) for l in _rows(text)]


def write_cameras(cams: Iterable[Camera]) -> str:
    return "".join(f"{c.id} {c.model} {c.width} {c.height} {' '.join(repr(float(v)) for v in c.params)}\n" for c in cams)


def write_images(rows: Iterable[tuple[int, str, int]], c2w_by_name: dict[str, np.ndarray]) -> str:
    """rows = (image_id, name, camera_id) -> images.txt with no 2D points (COLMAP triangulates them later)."""
    def one(image_id: int, name: str, cam: int) -> str:
        w2c = np.linalg.inv(c2w_by_name[name])
        q, t = rot_to_quat(w2c[:3, :3]), w2c[:3, 3]
        return f"{image_id} {' '.join(map(repr, q.tolist()))} {' '.join(map(repr, t.tolist()))} {cam} {name}\n\n"
    return "".join(one(*r) for r in rows)
