#!/usr/bin/env python3
"""Top-down contact sheet of the same room at eight rotations, so a wrong yaw is obvious."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("/root/cs152/work")
DT = np.dtype([("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])


def cloud(paths, n=8000):
    parts = []
    for p in paths:
        a = np.frombuffer(Path(p).read_bytes(), DT)
        xyz = a["pos"][a["rgba"][:, 3] > 64]
        step = max(1, len(xyz) // n)
        parts.append(xyz[::step][:n].astype(np.float64))
    return np.concatenate(parts)


def norm(p):
    y0 = np.percentile(p[:, 1], 8)
    h = max(np.percentile(p[:, 1], 92) - y0, 1e-3)
    med = np.median(p[:, [0, 2]], 0)
    q = np.empty((len(p), 2))
    q[:, 0] = (p[:, 0] - med[0]) / h
    q[:, 1] = (p[:, 2] - med[1]) / h
    return q


def spin(q, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    o = np.empty_like(q)
    o[:, 0] = c * q[:, 0] + s * q[:, 1]
    o[:, 1] = -s * q[:, 0] + c * q[:, 1]
    return o


def panel(ref, src, label):
    both = np.concatenate([ref, src])
    lo, hi = np.percentile(both, 3, 0), np.percentile(both, 97, 0)
    span = np.maximum(hi - lo, 1e-3)
    im = Image.new("RGB", (280, 300), (10, 12, 16))
    drw = ImageDraw.Draw(im)

    def pix(q, color):
        u = (q - lo) / span
        xs = (u[:, 0] * 250 + 14).astype(int)
        ys = ((1 - u[:, 1]) * 250 + 14).astype(int)
        for x, y in zip(xs[::2], ys[::2]):
            drw.point((int(x), int(y)), fill=color)

    pix(ref, (70, 130, 210))
    pix(src, (240, 170, 60))
    drw.text((8, 278), label, fill=(230, 230, 230))
    return im


def sheet(name, src_paths, ref):
    src = norm(cloud(src_paths))
    ref_n = norm(ref)
    sheet_im = Image.new("RGB", (280 * 4, 300 * 2), (0, 0, 0))
    for i, deg in enumerate((0, 45, 90, 135, 180, 225, 270, 315)):
        im = panel(ref_n, spin(src, deg), f"{name} {deg}")
        sheet_im.paste(im, ((i % 4) * 280, (i // 4) * 300))
    out = Path("/mnt/c/Users/ranji/152") / f"_tmp_yaw_{name}.png"
    sheet_im.save(out)
    print("wrote", out)


def main():
    ref = cloud([
        ROOT / "student_lounge/viewer_data/splats/v1.splat",
        ROOT / "student_lounge/viewer_data/splats/v4.splat",
    ])
    sheet("scout", [ROOT / "lounge_scout/viewer_data/splats/v1.splat"], ref)
    sheet("dec", [
        ROOT / "lounge_dec1/viewer_data/splats/v1.splat",
        ROOT / "lounge_dec1/viewer_data/splats/v2.splat",
        ROOT / "lounge_dec1/viewer_data/splats/v3.splat",
    ], ref)


if __name__ == "__main__":
    main()
