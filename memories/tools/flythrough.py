"""Render a 3D time-lapse of a place: the camera glides through the room along a smooth path while the visits
cross-fade in time order. Each frame is each visit's own trained splat seen from the same moving camera, so the
room changes around you as you move. The path only uses spots that EVERY visit filmed, so no visit smears.
Runs inside gsplat's Python (torch + gsplat), like timelapse.py, whose renderer and captions it reuses.

Usage (cwd = gsplat dir):
  python flythrough.py <place work dir> <out.mp4> [--seconds 40] [--waypoints 6] [--path path.json]
  python flythrough.py <place work dir> <preview dir> --preview [--waypoints 6] [--path path.json]

--preview renders every waypoint once per visit (no video), to check the route before the long render.
--path reuses or saves the route: {"waypoints": [index, ...], "ref": visit index} picks cameras of the ref visit.
If the file does not exist, the automatic route is written there."""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import timelapse as TL  # noqa: E402  (also sets up gsplat's examples import path)
from datasets.colmap import Parser  # noqa: E402

FPS = 30
RW, RH, FOV_Y = 1600, 900, 62.0          # landscape render, upscaled to 1920x1080
OUT_W, OUT_H = 1920, 1080


# ---------- pure maths: cameras, shared spots, a smooth route, the visit schedule ------------------------------------
def to_world(transform: np.ndarray, c2w_norm: np.ndarray) -> np.ndarray:
    """gsplat's normalised camera -> the COLMAP world (inverse of timelapse.to_visit_space)."""
    out = np.linalg.inv(transform) @ c2w_norm
    out[:3, :3] /= np.linalg.norm(out[:3, 0])
    return out


def shared_spots(cams: list[np.ndarray], ref: int, room: float, max_dist: float = 0.06,
                 max_angle: float = 25.0) -> np.ndarray:
    """Indices of the ref visit's cameras that every other visit also filmed: a camera of each visit within
    max_dist rooms and max_angle degrees of viewing direction."""
    cos = math.cos(math.radians(max_angle))
    keep = []
    for i, c in enumerate(cams[ref]):
        p, f = c[:3, 3], c[:3, 2]
        ok = all(np.any((np.linalg.norm(o[:, :3, 3] - p, axis=1) < max_dist * room) & (o[:, :3, 2] @ f > cos))
                 for k, o in enumerate(cams) if k != ref)
        if ok:
            keep.append(i)
    return np.array(keep, dtype=int)


def spread(points: np.ndarray, k: int) -> list[int]:
    """k well-spread indices (farthest-point sampling), starting from the point farthest from the middle."""
    if len(points) <= k:
        return list(range(len(points)))
    chosen = [int(np.argmax(np.linalg.norm(points - points.mean(0), axis=1)))]
    d = np.linalg.norm(points - points[chosen[0]], axis=1)
    while len(chosen) < k:
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, np.linalg.norm(points - points[nxt], axis=1))
    return chosen


def order_route(points: np.ndarray) -> list[int]:
    """A short open route through the points: start at one end, then always the nearest unvisited point."""
    n = len(points)
    if n <= 2:
        return list(range(n))
    far = np.linalg.norm(points[:, None] - points[None], axis=2)
    start = int(np.argmax(far.max(1)))
    route, left = [start], set(range(n)) - {start}
    while left:
        nxt = min(left, key=lambda j: far[route[-1], j])
        route.append(nxt)
        left.remove(nxt)
    return route


def catmull_rom(p: np.ndarray, u: float) -> np.ndarray:
    """Point on a Catmull-Rom spline through the rows of p, u in [0, 1] (ends are clamped)."""
    n = len(p)
    if n == 1:
        return p[0]
    s = min(max(u, 0.0), 1.0) * (n - 1)
    i = min(int(s), n - 2)
    t = s - i
    p0, p1, p2, p3 = p[max(i - 1, 0)], p[i], p[i + 1], p[min(i + 2, n - 1)]
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)


def look(pos: np.ndarray, fwd: np.ndarray, up: np.ndarray) -> np.ndarray:
    """OpenCV camera->world (x right, y down, z forward) at pos, looking along fwd, with world up = up."""
    z = fwd / np.linalg.norm(fwd)
    y = -up + (up @ z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, pos
    return c2w


def route_sampler(waypoints: list[np.ndarray], up: np.ndarray, samples: int = 2000):
    """Camera at fraction a of the route's LENGTH (constant speed): smooth positions and smooth viewing directions."""
    pos = np.array([w[:3, 3] for w in waypoints])
    fwd = np.array([w[:3, 2] for w in waypoints])
    us = np.linspace(0, 1, samples)
    pts = np.array([catmull_rom(pos, u) for u in us])
    length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    length /= max(length[-1], 1e-9)

    def camera(a: float) -> np.ndarray:
        u = float(np.interp(min(max(a, 0.0), 1.0), length, us))
        return look(catmull_rom(pos, u), catmull_rom(fwd, u), up)
    return camera


def visit_weights(a: float, n: int, fade: float = 0.35) -> list[float]:
    """Visit weights at fraction a of the flight: each visit gets an equal share, with a smooth cross-fade of
    `fade` (as a share of one visit's time) into the next."""
    w = [0.0] * n
    s = min(max(a, 0.0), 1.0) * n
    k = min(int(s), n - 1)
    r = s - k
    if k == n - 1 or r <= 1 - fade:
        w[k] = 1.0
    else:
        b = (r - (1 - fade)) / fade
        b = b * b * (3 - 2 * b)
        w[k], w[k + 1] = 1 - b, b
    return w


# ---------- imperative shell: load the place, render, write frames --------------------------------------------------
def load_cameras(work: Path, dates: list[dict]) -> list[np.ndarray]:
    out = []
    for d in dates:
        parser = Parser(data_dir=str(work / "dates" / d["id"]), factor=2, normalize=True, test_every=8)
        out.append(np.array([to_world(parser.transform, c) for c in parser.camtoworlds]))
    return out


def overlay(place: "TL.Place", render: np.ndarray, weights: list[float], shown: list[int]) -> Image.Image:
    """Full-screen render with the date, a timeline, and what changed since the visit shown before."""
    dates = place.dates
    now = int(np.argmax(weights))
    im = Image.fromarray((render * 255).astype(np.uint8)).resize((OUT_W, OUT_H), Image.LANCZOS)
    panel = Image.new("RGBA", (OUT_W, 230), (2, 3, 6, 190))
    im.paste(panel, (0, OUT_H - 230), panel)
    d = ImageDraw.Draw(im)
    x0, y0 = 70, OUT_H - 205
    d.text((x0, y0), place.scene["title"].split(" - ")[0], font=TL.font("consola.ttf", 24), fill=TL.CYAN)
    d.text((x0, y0 + 36), TL.long_date(dates[now]["date"]), font=TL.font("segoeui.ttf", 46), fill=TL.AMBER)
    d.text((x0, y0 + 100), f"visit {now + 1} of {len(dates)}", font=TL.font("consola.ttf", 24), fill=TL.MIST)
    tx, ty, tw = x0, OUT_H - 50, 820                      # timeline with a marker that slides with the fade
    d.line((tx, ty, tx + tw, ty), fill=(70, 78, 96), width=2)
    for k, dd in enumerate(dates):
        px = tx + tw * k / max(1, len(dates) - 1)
        col = TL.VISIT_COLORS[k % len(TL.VISIT_COLORS)] if k in shown else (60, 66, 80)   # left-out visits are dim
        d.line((px, ty - 9, px, ty + 9), fill=col, width=4)
    pos = sum(w * k for k, w in enumerate(weights)) / max(1, len(dates) - 1)
    d.rectangle((tx + tw * pos - 3, ty - 15, tx + tw * pos + 3, ty + 15), fill=TL.AMBER)
    cx = 1080                                              # what changed since the visit shown before
    before = [k for k in shown if k < now]
    if not before:
        d.text((cx, y0 + 10), "first visit shown", font=TL.font("segoeui.ttf", 32), fill=TL.MIST)
    else:
        prev = before[-1]
        added, removed = TL.diff(dates[prev].get("objects", []), dates[now].get("objects", []))
        d.text((cx, y0), f"changed since visit {prev + 1}", font=TL.font("consola.ttf", 24), fill=TL.MIST)
        items = [("+", o, TL.PLUS) for o in added] + [("−", o, TL.MINUS) for o in removed]
        for j, (sign, o, col) in enumerate(items[:6]):     # two columns of three, so the list stays in the panel
            d.text((cx + (j // 3) * 380, y0 + 40 + (j % 3) * 40), f"{sign} {o.replace('_', ' ')}",
                   font=TL.font("segoeui.ttf", 28), fill=col)
        if not items:
            d.text((cx, y0 + 40), "nothing tagged", font=TL.font("segoeui.ttf", 30), fill=TL.MIST)
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--waypoints", type=int, default=6)
    ap.add_argument("--path", type=Path)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--skip", type=int, nargs="*", default=[], help="visit numbers (1-based) to leave out of the video")
    a = ap.parse_args()

    TL.RW, TL.RH, TL.FOV_Y = RW, RH, FOV_Y              # the shared renderer, at landscape size
    place = TL.Place(a.work)
    n = len(place.dates)
    cams = load_cameras(a.work, place.dates)
    allpos = np.concatenate(cams)[:, :3, 3]
    allpos = allpos[:: max(1, len(allpos) // 600)]       # the room size in COLMAP units, as finish.room_scale measures it
    room = float(np.percentile(np.linalg.norm(allpos[:, None] - allpos[None], axis=2), 90)) or 1.0
    up = -np.mean([c[:, :3, 1].mean(0) for c in cams], axis=0)
    up /= np.linalg.norm(up)

    if a.path and a.path.exists():
        spec = json.loads(a.path.read_text())
        ref, picks = spec["ref"], spec["waypoints"]
    else:
        ref = int(np.argmin([len(c) for c in cams]))     # the sparsest visit limits where everyone filmed
        shared = shared_spots(cams, ref, room)
        level = [i for i in shared if abs(cams[ref][i][:3, 2] @ up) < 0.3]   # held level, not at floor or ceiling
        cand = np.array(level if len(level) >= a.waypoints else shared, dtype=int)
        if len(cand) == 0:
            raise SystemExit("no spot was filmed by every visit; pass --path with hand-picked waypoints")
        picks_local = spread(cams[ref][cand][:, :3, 3], a.waypoints)
        order = order_route(cams[ref][cand][picks_local][:, :3, 3])
        picks = [int(cand[picks_local[o]]) for o in order]
        if a.path:
            a.path.write_text(json.dumps({"ref": ref, "waypoints": picks}, indent=1))
        print(f"route: visit {ref + 1}, {len(shared)} shared spots, waypoints {picks}", flush=True)
    waypoints = [cams[ref][i] for i in picks]

    if a.preview:
        a.out.mkdir(parents=True, exist_ok=True)
        for j, c2w in enumerate(waypoints):
            for v in range(n):
                img = place.render(v, c2w)
                Image.fromarray((img * 255).astype(np.uint8)).resize((480, 270)).save(a.out / f"w{j}_v{v + 1}.jpg")
        print(f"preview: {len(waypoints)} waypoints x {n} visits in {a.out}")
        return

    camera = route_sampler(waypoints, up)
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           f"{OUT_W}x{OUT_H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "19",
                           "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(a.out)],
                          stdin=subprocess.PIPE)
    shown = [v for v in range(n) if v + 1 not in a.skip]
    steps = int(a.seconds * FPS)
    for i in range(steps):
        frac = i / max(1, steps - 1)
        w = [0.0] * n
        for v, wv in zip(shown, visit_weights(frac, len(shown))):
            w[v] = wv
        c2w = camera(frac)
        img = sum(wv * place.render(v, c2w) for v, wv in enumerate(w) if wv > 1e-3)
        ff.stdin.write(overlay(place, img, w, shown).tobytes())
        if i % (FPS * 5) == 0:
            print(f"{i}/{steps} frames", flush=True)
    ff.stdin.close()
    ff.wait()
    print(f"wrote {a.out}: {steps} frames, {steps / FPS:.0f} s")


if __name__ == "__main__":
    main()
