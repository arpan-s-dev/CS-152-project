#!/usr/bin/env python3
"""Time lapse of one student lounge. Every visit's render is already in the same viewer frame.
The camera moves through spots that every visit filmed, and the visits cross-fade."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/mnt/c/Users/ranji/152/memories/tools")
import flythrough as F
import timelapse as TL
from gsplat import rasterization

DT = np.dtype([("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
UP = np.array([0.0, 1.0, 0.0])


def cameras_of(date):
    rows = np.asarray(date["cameras"], dtype=np.float64)
    return np.stack([F.look(p, f, UP) for p, f in zip(rows[:, :3], rows[:, 3:])])


def load_splat(path, device):
    raw = np.frombuffer(Path(path).read_bytes(), DT)
    quats = (raw["rot"].astype(np.float32) - 128.0) / 128.0
    rgb = raw["rgba"][:, :3].astype(np.float32) / 255.0
    return {
        "means": torch.tensor(np.array(raw["pos"]), device=device),
        "quats": torch.tensor(quats, device=device),
        "scales": torch.tensor(np.array(raw["scale"]), device=device),
        "opacities": torch.tensor(raw["rgba"][:, 3].astype(np.float32) / 255.0, device=device),
        "colors": torch.tensor(rgb, device=device),
    }


def render(splat, c2w, K):
    view = torch.linalg.inv(torch.tensor(c2w, dtype=torch.float32, device="cuda"))[None]
    img, _, _ = rasterization(
        splat["means"], splat["quats"], splat["scales"], splat["opacities"], splat["colors"],
        view, K, F.RW, F.RH, sh_degree=None, near_plane=0.01, far_plane=1e10,
    )
    return img[0].clamp(0, 1).cpu().numpy()


def main():
    work = Path("/root/cs152/work/student_lounge")
    out = Path(sys.argv[1])
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 48.0
    scene = json.loads((work / "viewer_data/scene.json").read_text())
    # Nov 18 at 5:19 PM stays out. December and the 1896-frame walk stay in once they share this room.
    good = ("2026-11-18T17:08", "2026-11-18T21:20", "2026-11-24T12:48", "2026-11-24T16:23",
            "2026-12-01T16:22", "2026-12-01T19:08", "2026-12-01T19:42")
    dates = [d for d in scene["dates"] if d.get("date") in good]
    print("good visits", [(d["date"], d.get("n_frames")) for d in dates], flush=True)
    if len(dates) < 2:
        raise SystemExit("need at least two good renders")
    scene = dict(scene, dates=dates, title="Student lounge")
    bag = type("Bag", (), {})()
    bag.scene, bag.dates = scene, dates
    cams = [cameras_of(d) for d in dates]
    room = float(scene.get("room_scale") or 8.5372)
    shared, ref, dist = None, 0, 0.06
    for dist in (0.06, 0.1, 0.16, 0.25):
        ref = int(np.argmax([len(c) for c in cams]))
        shared = F.shared_spots(cams, ref, room, max_dist=dist)
        print(f"shared spots {len(shared)} at {dist} rooms", flush=True)
        if len(shared) >= 6:
            break
    if shared is None or len(shared) < 4:
        raise SystemExit("no spot was filmed by every visit")
    level = [i for i in shared if abs(cams[ref][i][:3, 2] @ UP) < 0.35]
    cand = np.array(level if len(level) >= 6 else shared, dtype=int)
    picks_local = F.spread(cams[ref][cand][:, :3, 3], 6)
    order = F.order_route(cams[ref][cand][picks_local][:, :3, 3])
    picks = [int(cand[picks_local[o]]) for o in order]
    print(f"route visit {ref + 1}, waypoints {picks}", flush=True)
    camera = F.route_sampler([cams[ref][i] for i in picks], UP)
    print("loading the renders", flush=True)
    splats = [load_splat(work / "viewer_data" / d["splat"], "cuda") for d in dates]
    fy = (F.RH / 2) / np.tan(np.radians(F.FOV_Y) / 2)
    K = torch.tensor([[fy, 0, F.RW / 2], [0, fy, F.RH / 2], [0, 0, 1]], dtype=torch.float32, device="cuda")[None]
    import subprocess
    steps = int(seconds * F.FPS)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
         f"{F.OUT_W}x{F.OUT_H}", "-r", str(F.FPS), "-i", "-", "-c:v", "libx264", "-crf", "19",
         "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE)
    with torch.no_grad():
        for i in range(steps):
            frac = i / max(1, steps - 1)
            weights = F.visit_weights(frac, len(dates))
            c2w = camera(frac)
            acc = None
            for v, w in enumerate(weights):
                if w <= 1e-3:
                    continue
                pic = render(splats[v], c2w, K)
                acc = w * pic if acc is None else acc + w * pic
            ff.stdin.write(F.overlay(bag, acc, weights).tobytes())
            if i % (F.FPS * 5) == 0:
                print(f"{i}/{steps} frames", flush=True)
    ff.stdin.close()
    ff.wait()
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
