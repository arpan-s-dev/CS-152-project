"""Render a time-lapse video of a place: from spots that every visit filmed, the camera holds still (with a slow
push-in) while the visits cross-fade in time order. Each visit's own trained splat is rendered from the SAME camera,
so what changes on screen is what changed in the place. Runs inside gsplat's Python (torch + gsplat).

Usage (cwd = gsplat dir):
  python timelapse.py <place work dir> <spots.json> <out.mp4> [spot names, one per spot ...]

spots.json: {"room": float, "spots": [{"c2w": 4x4 camera->world in the COLMAP model (OpenCV axes),
                                        "visits": [indices of the visits to show here] (default: all),
                                        "push": slow push-in, in rooms (default 0.035)}, ...]}
A visit whose model smears at a spot (it never filmed that view) can be left out; its tick is drawn dimmed.
The captions (dates, what changed) come from the place's viewer_data/scene.json."""
import json
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.getcwd(), "examples"))             # gsplat's examples (datasets.colmap)
from datasets.colmap import Parser                                      # noqa: E402
from gsplat import rasterization                                        # noqa: E402

FPS, HOLD, FADE, PUSH = 30, 1.7, 1.0, 0.035     # seconds per visit, seconds per cross-fade, push-in (rooms)
RW, RH, FOV_Y = 720, 1280, 68.0                 # render size (portrait, like the phone) and vertical view (degrees)
OUT_W, OUT_H = 1920, 1080
VOID, BONE, MIST, AMBER, CYAN = (2, 3, 6), (230, 234, 240), (140, 149, 168), (242, 180, 90), (79, 227, 255)
PLUS, MINUS = (126, 224, 161), (255, 143, 163)
VISIT_COLORS = [(242, 180, 90), (182, 156, 255), (126, 224, 161), (255, 143, 163), (111, 168, 255)]
FONTS = Path("/mnt/c/Windows/Fonts")


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    for p in (FONTS / name, Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")):
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def to_visit_space(transform: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """COLMAP camera -> gsplat's normalised space for one visit (as gsplat's transform_cameras: keep R orthonormal)."""
    out = transform @ c2w
    out[:3, :3] /= np.linalg.norm(out[:3, 0])
    return out


def schedule(n: int) -> tuple[float, list]:
    """Seconds for one spot, and visit weights at time t (hold each visit, cross-fade to the next)."""
    total = n * HOLD + (n - 1) * FADE

    def weights(t: float) -> list[float]:
        w = [0.0] * n
        k, r = divmod(t, HOLD + FADE)
        k = int(min(k, n - 1))
        if r <= HOLD or k == n - 1:
            w[k] = 1.0
        else:
            a = (r - HOLD) / FADE
            a = a * a * (3 - 2 * a)
            w[k], w[k + 1] = 1 - a, a
        return w
    return total, weights


def diff(before: list, after: list) -> tuple[list, list]:
    return [o for o in after if o not in before], [o for o in before if o not in after]


def long_date(iso: str) -> str:
    d = datetime.fromisoformat(iso)
    day = d.strftime("%a, %b %-d, %Y")
    return f"{day}, {d.strftime('%-I:%M %p')}" if "T" in iso else day


class Place:
    def __init__(self, work: Path):
        self.scene = json.loads((work / "viewer_data" / "scene.json").read_text())
        # A visit placed from another build (the lounge's v8, from Room Scout) has no model here: leave it out.
        self.dates = [d for d in self.scene["dates"] if (work / "dates" / d["id"] / "sparse").exists()]
        for d in self.scene["dates"]:
            if d not in self.dates:
                print(f"left out {d['id']}: no model in {work / 'dates'}")
        self.visits = []
        for d in self.dates:
            parser = Parser(data_dir=str(work / "dates" / d["id"]), factor=2, normalize=True, test_every=8)
            ckpt = next((work / "results" / d["id"] / "ckpts").glob("ckpt_*_rank0.pt"))
            s = torch.load(ckpt, map_location="cuda", weights_only=False)["splats"]
            self.visits.append({"transform": parser.transform, "means": s["means"], "quats": s["quats"],
                                "scales": torch.exp(s["scales"]), "opacities": torch.sigmoid(s["opacities"]),
                                "colors": torch.cat([s["sh0"], s["shN"]], 1)})
        fy = (RH / 2) / math.tan(math.radians(FOV_Y) / 2)
        self.K = torch.tensor([[fy, 0, RW / 2], [0, fy, RH / 2], [0, 0, 1]], dtype=torch.float32, device="cuda")[None]

    @torch.no_grad()
    def render(self, v: int, c2w_world: np.ndarray) -> np.ndarray:
        g = self.visits[v]
        c2w = torch.tensor(to_visit_space(g["transform"], c2w_world), dtype=torch.float32, device="cuda")
        img, _, _ = rasterization(g["means"], g["quats"], g["scales"], g["opacities"], g["colors"],
                                  torch.linalg.inv(c2w)[None], self.K, RW, RH, sh_degree=3, near_plane=0.01,
                                  far_plane=1e10)
        return img[0].clamp(0, 1).cpu().numpy()


def frame(place: Place, render: np.ndarray, weights: list, spot: int, n_spots: int, name: str,
          shown: list | None = None) -> Image.Image:
    """One 1920x1080 frame: the render on the left, what you are looking at and when on the right."""
    dates = place.dates
    shown = list(range(len(dates))) if shown is None else shown
    now = int(np.argmax(weights))
    im = Image.new("RGB", (OUT_W, OUT_H), VOID)
    pic = Image.fromarray((render * 255).astype(np.uint8)).resize((round(OUT_H * RW / RH), OUT_H), Image.LANCZOS)
    im.paste(pic, (150, 0))
    d = ImageDraw.Draw(im)
    x = 150 + pic.width + 90
    title = place.scene["title"].split(" - ")[0]
    d.text((x, 120), f"{title}, spot {spot + 1} of {n_spots}", font=font("consola.ttf", 24), fill=CYAN)
    d.text((x, 160), name, font=font("segoeuil.ttf", 72), fill=BONE)
    d.text((x, 270), long_date(dates[now]["date"]), font=font("segoeui.ttf", 40), fill=AMBER)
    d.text((x, 325), f"visit {now + 1} of {len(dates)}", font=font("consola.ttf", 24), fill=MIST)
    # the timeline: one tick per visit, a marker that slides with the cross-fade
    tx, ty, tw = x, 400, 760
    d.line((tx, ty, tx + tw, ty), fill=(40, 48, 64), width=2)
    pos = sum(w * k for k, w in enumerate(weights)) / max(1, len(dates) - 1)
    for k, dd in enumerate(dates):
        px = tx + tw * k / max(1, len(dates) - 1)
        here = k in shown
        d.line((px, ty - 10, px, ty + 10), fill=VISIT_COLORS[k % len(VISIT_COLORS)] if here else (60, 66, 80), width=4)
        when = datetime.fromisoformat(dd["date"])
        lines = [when.strftime("%b %-d"), when.strftime("%-I:%M %p") if here else "not here"]
        for j, label in enumerate(lines):                # two short lines, so neighbouring visits never collide
            lw = d.textlength(label, font=font("consola.ttf", 20))
            d.text((min(max(px - lw / 2, tx), tx + tw - lw), ty + 18 + 26 * j), label, font=font("consola.ttf", 20),
                   fill=AMBER if k == now else MIST if here else (70, 76, 92))
    d.rectangle((tx + tw * pos - 3, ty - 16, tx + tw * pos + 3, ty + 16), fill=AMBER)
    # what changed since the visit before
    y = 500
    before = [k for k in shown if k < now]
    if not before:
        d.text((x, y), "first visit shown here", font=font("segoeui.ttf", 30), fill=MIST)
    else:
        added, removed = diff(dates[before[-1]].get("objects", []), dates[now].get("objects", []))
        d.text((x, y), f"changed in the place since visit {before[-1] + 1}", font=font("consola.ttf", 24), fill=MIST)
        y += 50
        for sign, items, col in (("+", added, PLUS), ("−", removed, MINUS)):
            for o in items:
                d.text((x, y), f"{sign} {o.replace('_', ' ')}", font=font("segoeui.ttf", 34), fill=col)
                y += 48
        if not (added or removed):
            d.text((x, y), "nothing tagged", font=font("segoeui.ttf", 30), fill=MIST)
    d.text((x, OUT_H - 90), "Each visit's own 3D model, seen from the same spot.", font=font("consola.ttf", 22),
           fill=MIST)
    return im


def main() -> None:
    work, spots_file, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    data = json.loads(spots_file.read_text())
    room, spots = data["room"], data["spots"]
    names = sys.argv[4:] + [f"Spot {k + 1}" for k in range(len(sys.argv) - 4, len(spots))]
    place = Place(work)
    n = len(place.dates)
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           f"{OUT_W}x{OUT_H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "19",
                           "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                          stdin=subprocess.PIPE)
    frames = 0
    for k, spot in enumerate(spots):
        c2w = np.array(spot["c2w"], dtype=np.float64)
        fwd = c2w[:3, 2]
        shown = spot.get("visits", list(range(n)))
        total, sub = schedule(len(shown))

        def weights(t: float) -> list[float]:      # weights over ALL visits, zero for the ones not shown here
            w = [0.0] * n
            for k, wk in zip(shown, sub(t)):
                w[k] = wk
            return w
        steps = int(total * FPS)
        for i in range(steps):
            t = i / FPS
            w = weights(t)
            cam = c2w.copy()
            push = spot.get("push", PUSH)                 # close-ups need less: the camera must not enter objects
            cam[:3, 3] = c2w[:3, 3] + fwd * room * push * (2 * i / max(1, steps - 1) - 1)
            img = sum(wv * place.render(v, cam) for v, wv in enumerate(w) if wv > 1e-3)
            ff.stdin.write(frame(place, img, w, k, len(spots), names[k], shown).tobytes())
            frames += 1
        print(f"spot {k + 1}/{len(spots)} ({names[k]}): {steps} frames", flush=True)
    ff.stdin.close()
    ff.wait()
    print(f"wrote {out}: {frames} frames, {frames / FPS:.0f} s")


if __name__ == "__main__":
    main()
