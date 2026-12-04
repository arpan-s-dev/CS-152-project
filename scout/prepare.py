"""Turn a Room Scout recording into the inputs of a 3D build: sharp frames of both lenses, their lens data, and where
the phone measured each one (metres, gravity up).

  python prepare.py <session_dir> <work_dir> [prefix]

Writes <work_dir>/frames/s0m_*.jpg (main lens) and s0w_*.jpg (ultra-wide), lists, and measured.json. Another recording
of the same place gets its own prefix (s1, s2, ...): frames s1m_*, lists list_s1*.txt and measured_s1.json, so it can
join the first recording's model as a second visit. The pure functions are tested in test_scout.py; only main() touches
files."""
from __future__ import annotations

import json
import os
import sys
from bisect import bisect_left
from pathlib import Path
from typing import NamedTuple, Sequence

import numpy as np


class Shot(NamedTuple):
    name: str            # file name in the recording
    lens: str            # "m" main, "w" ultra-wide
    i: int               # frame number, shared by both lenses of one moment
    t: int               # camera clock, ns
    sharp: float         # measured sharpness of the main picture of that moment


def slerp(a: np.ndarray, b: np.ndarray, u: float) -> np.ndarray:
    """Between two unit quaternions (x, y, z, w)."""
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        q = a + u * (b - a)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - u) * th) * a + np.sin(u * th) * b) / np.sin(th)
    return q / np.linalg.norm(q)


def rot(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def c2w_cv(t: Sequence[float], q: Sequence[float]) -> np.ndarray:
    """ARCore camera -> world (OpenGL axes) as a 4x4 in OpenCV camera axes (x right, y down, z forward)."""
    T = np.eye(4)
    T[:3, :3] = rot(np.asarray(q, float)) @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = t
    return T


class Track(NamedTuple):
    """Where the main lens was at every camera frame (poses.csv), to look up any moment in between."""
    t: list[int]
    p: np.ndarray
    q: np.ndarray

    def at(self, t: int, max_gap: int = 150_000_000) -> np.ndarray | None:
        k = bisect_left(self.t, t)
        if k == 0 or k >= len(self.t):
            j = min(max(k, 0), len(self.t) - 1)
            return c2w_cv(self.p[j], self.q[j]) if abs(self.t[j] - t) < max_gap else None
        a, b = k - 1, k
        if self.t[b] - self.t[a] > max_gap:
            return None
        u = (t - self.t[a]) / (self.t[b] - self.t[a])
        return c2w_cv(self.p[a] * (1 - u) + self.p[b] * u, slerp(self.q[a], self.q[b], u))


def read_track(csv: str) -> Track:
    head, *rows = [l for l in csv.splitlines() if l.strip()]
    c = head.split(",")
    col = {k: c.index(k) for k in ("t_cam_ns", "tx", "ty", "tz", "qx", "qy", "qz", "qw", "tracking")}
    ok = [r.split(",") for r in rows]
    ok = [r for r in ok if len(r) >= len(c) and r[col["tx"]] and r[col["tracking"]] == "TRACKING"]
    t = [int(r[col["t_cam_ns"]]) for r in ok]
    keep = [i for i in range(len(t)) if i == 0 or t[i] > t[i - 1]]
    f = lambda *ks: np.array([[float(ok[i][col[k]]) for k in ks] for i in keep])
    return Track([t[i] for i in keep], f("tx", "ty", "tz"), f("qx", "qy", "qz", "qw"))


def rig(main: dict, wide: dict) -> np.ndarray:
    """4x4: ultra-wide camera -> main camera, from the factory calibration. Android stores each lens as rotation (x,y,z,w,
    sensor -> ... ) and translation of its optical centre; only the difference between the two matters here."""
    Rm, Rw = rot(np.array(main["pose_rotation"], float)), rot(np.array(wide["pose_rotation"], float))
    # Android: p_camera = R * (p_device - t).  So wide camera -> device -> main camera:
    T = np.eye(4)
    T[:3, :3] = Rm @ Rw.T
    T[:3, 3] = Rm @ (np.array(wide["pose_translation"], float) - np.array(main["pose_translation"], float))
    return T


def lens_at(cal: dict, size: Sequence[int]) -> tuple[float, float, float, float]:
    """Factory lens (in full-sensor pixels) -> fx, fy, cx, cy of a picture that keeps the full sensor width, cut evenly."""
    fx, fy, cx, cy, _ = cal["intrinsic_calibration"]
    W, H = cal["active_array"]
    s = size[0] / W
    return fx * s, fy * s, cx * s, cy * s - (H * s - size[1]) / 2


def sharp_enough(shots: Sequence[Shot], window: int = 5, keep: float = 0.75) -> list[int]:
    """Drop pictures clearly blurrier than their neighbours (blur is relative: plain walls are never sharp)."""
    def ok(k: int) -> bool:
        near = sorted(s.sharp for s in shots[max(0, k - window):k + window + 1])
        return shots[k].sharp >= keep * near[len(near) // 2]
    return [k for k in range(len(shots)) if ok(k)]


def frames_of(events: Sequence[dict]) -> list[dict]:
    return [e for e in events if e.get("type") == "frame"]


def parse(text: str) -> list[dict]:
    out = []
    for l in text.splitlines():
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            pass
    return out


def plan(events: Sequence[dict], have: set[str], session: dict, track: Track, prefix: str = "s0") -> list[dict]:
    """Every picture to use, with its lens and measured position. Pure."""
    fr = frames_of(events)
    shots = [Shot(f["name"], "m", f["i"], f["t_cam"], f["sharp"]) for f in fr]
    good = {shots[k].i for k in sharp_enough(shots)}
    R = rig(session["wide"]["main"], session["wide"]["wide"]) if session.get("wide") else None

    def rows(f: dict):
        if f["i"] not in good:
            return
        T = track.at(f["t_cam"])
        if f["name"] in have and T is not None:
            yield {"src": f["name"], "name": f"{prefix}m_{f['i']:05d}.jpg", "lens": "m", "size": f["k"][4:6], "k": f["k"][:4],
                   "c2w": T.tolist(), "sharp": f["sharp"], "blur_px": f["blur_px"], "i": f["i"]}
        w = f.get("wide")
        if w and R is not None and w["name"] in have:
            Tw = track.at(w["t_cam"])
            if Tw is not None:
                yield {"src": w["name"], "name": f"{prefix}w_{f['i']:05d}.jpg", "lens": "w", "size": w["size"],
                       "k": list(lens_at(session["wide"]["wide"], w["size"])), "c2w": (Tw @ R).tolist(), "i": f["i"]}
    return [r for f in fr for r in rows(f)]


def main(session_dir: str, work: str, prefix: str = "s0") -> None:
    src, dst = Path(session_dir), Path(work)
    events = parse((src / "events.jsonl").read_text(encoding="utf-8"))
    session = json.loads((src / "session.json").read_text(encoding="utf-8"))
    track = read_track((src / "poses.csv").read_text(encoding="utf-8"))
    items = plan(events, {p.name for p in src.iterdir()}, session, track, prefix)
    frames = dst / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    for r in items:
        to = frames / r["name"]
        if not to.exists():
            to.write_bytes((src / r["src"]).read_bytes())
    for lens in "mw":
        mine = [r for r in items if r["lens"] == lens]
        (dst / f"list_{prefix}{lens}.txt").write_text("".join(r["name"] + "\n" for r in mine))
        if mine:
            k = mine[0]["k"]
            print(f"{'main' if lens == 'm' else 'ultra-wide'}: {len(mine)} pictures {mine[0]['size']}, lens fx {k[0]:.1f} fy {k[1]:.1f} cx {k[2]:.1f} cy {k[3]:.1f}")
    measured = "measured.json" if prefix == "s0" else f"measured_{prefix}.json"      # the first visit's sets the frame
    (dst / measured).write_text(json.dumps({"session": session["id"], "items": items}))
    print(f"{len(frames_of(events))} moments recorded, {len({r['i'] for r in items})} kept (sharp, with a known position)")


if __name__ == "__main__":
    main(*sys.argv[1:4])
