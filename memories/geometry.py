"""Camera geometry as pure numpy functions. Poses are 4x4 camera->world matrices in the OpenCV convention
(x right, y down, z forward), which is what DA3-Streaming and COLMAP use."""
from __future__ import annotations

from typing import Sequence

import numpy as np


# ---------- rotations ------------------------------------------------------------------------------------------
def rot_to_quat(R: np.ndarray) -> np.ndarray:
    """3x3 rotation -> unit quaternion (w, x, y, z)."""
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = np.empty(4)
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = q / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def quat_to_rot(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product, broadcasting over leading dims; quaternions are (..., 4) as (w, x, y, z)."""
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], -1)


def similarity_parts(M: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """4x4 similarity (s*R | t) -> (s, R, t)."""
    s = float(np.cbrt(np.linalg.det(M[:3, :3])))
    return s, M[:3, :3] / s, M[:3, 3]


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector a onto unit vector b (Rodrigues)."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -1 + 1e-9:                                  # opposite: rotate 180 degrees about any perpendicular axis
        p = np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0])
        p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


# ---------- cameras ----------------------------------------------------------------------------------------------
def centers(c2w: np.ndarray) -> np.ndarray:
    return c2w[:, :3, 3]


def forwards(c2w: np.ndarray) -> np.ndarray:
    return c2w[:, :3, 2]


def up_vector(c2w: np.ndarray) -> np.ndarray:
    """Average 'up' of the cameras (OpenCV up is -y). People hold phones roughly upright, so this is the room's up."""
    u = (c2w[:, :3, :3] @ np.array([0.0, -1.0, 0.0])).mean(0)
    return u / np.linalg.norm(u)


def viewer_frame(c2w: np.ndarray) -> np.ndarray:
    """4x4 rigid transform into the viewer's world: room up = +Y (three.js), origin = middle of the camera path."""
    R = rotation_between(up_vector(c2w), np.array([0.0, 1.0, 0.0]))
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = -R @ centers(c2w).mean(0)
    return M


def apply(M: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """Move cameras by a similarity M, keeping their rotations orthonormal (scale goes into positions only)."""
    s, _, _ = similarity_parts(M)
    out = M @ c2w
    out[..., :3, :3] /= s
    return out


def room_scale(c2w: np.ndarray) -> float:
    c = centers(c2w)
    return float(np.percentile(np.linalg.norm(c[:, None] - c[None], axis=2), 90)) or 1.0


def view_distance(c2w: np.ndarray, room: float) -> np.ndarray:
    """N x N 'how different are these two views' score: distance (in room sizes) + 0.5 x angle (radians)."""
    c, z = centers(c2w), forwards(c2w)
    d = np.linalg.norm(c[:, None] - c[None], axis=2) / room
    ang = np.arccos(np.clip(z @ z.T, -1, 1))
    return d + 0.5 * ang


def choose_pairs(c2w: np.ndarray, groups: Sequence[str], seq: int = 5, same: int = 8, cross: int = 4,
                 max_angle_deg: float = 60.0) -> tuple[tuple[int, int], ...]:
    """Which image pairs COLMAP should match: time neighbours, nearest views on the same date, and nearest views
    from every other date (looking roughly the same way). The cross-date pairs tie the dates into one space."""
    g = np.asarray(groups)
    score = view_distance(c2w, room_scale(c2w))
    np.fill_diagonal(score, np.inf)
    z = forwards(c2w)
    ang = np.arccos(np.clip(z @ z.T, -1, 1))

    def pairs_for(i: int) -> set[tuple[int, int]]:
        mine = np.flatnonzero(g == g[i])
        out = {(i, int(j)) for j in mine[(mine > i) & (mine <= i + seq)]}
        out |= {(i, int(j)) for j in mine[np.argsort(score[i, mine])][:same]}
        for other in sorted(set(groups) - {g[i]}):
            cand = np.flatnonzero((g == other) & (ang[i] < np.radians(max_angle_deg)))
            out |= {(i, int(j)) for j in cand[np.argsort(score[i, cand])][:cross]}
        return out

    every = set().union(*(pairs_for(i) for i in range(len(g)))) if len(g) else set()
    return tuple(sorted({(min(a, b), max(a, b)) for a, b in every if a != b}))


def backproject(depth: np.ndarray, conf: np.ndarray, K: np.ndarray, image: np.ndarray, c2w: np.ndarray,
                step: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Depth map -> world points + colours, keeping the more confident half (every `step`-th pixel)."""
    z, c = depth[::step, ::step], conf[::step, ::step]
    v, u = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
    m = c > np.median(c)
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)[m]
    return cam @ c2w[:3, :3].T + c2w[:3, 3], image[::step, ::step][m]


def nearest_index(times: Sequence[float], t: float) -> int:
    return int(np.argmin(np.abs(np.asarray(times) - t)))


def fov_y_deg(f: float, height: float) -> float:
    return float(np.degrees(2 * np.arctan(height / (2 * f))))


def partner_pairs(score: np.ndarray, walks: Sequence[str], same: int, other: int, seq: int,
                  skip: set[tuple[int, int]] = frozenset()) -> list[tuple[int, int]]:
    """Which image pairs to match fully, from an (N, N) overlap score: each image's best partners in its own walk, its
    best in EVERY other walk (they tie walks and visits together) and its neighbours in time. Sorted (i < j)."""
    groups = {w: np.array([k for k, v in enumerate(walks) if v == w]) for w in dict.fromkeys(walks)}
    out: set[tuple[int, int]] = set()
    for i, w in enumerate(walks):
        for g, members in groups.items():
            cand = members[members != i]
            best = cand[np.argsort(-score[i, cand], kind="stable")[: same if g == w else other]]
            out |= {(min(i, int(j)), max(i, int(j))) for j in best}
        out |= {(i, j) for j in range(i + 1, min(len(walks), i + seq + 1)) if walks[j] == w}
    return sorted(out - skip)
