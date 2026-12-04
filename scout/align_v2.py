#!/usr/bin/env python3
"""Second alignment pass. Scores the floor plan (mid-height points) by chamfer distance,
and tries several scales. Writes an overlay for the best pose, before any point snapping."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, distance_transform_edt

ROOT = Path("/root/cs152/work")
NOV = ROOT / "student_lounge"
DT = np.dtype([("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
LIM, N = 3.2, 192


def cloud(paths, n=14000):
    parts = []
    for p in paths:
        a = np.frombuffer(Path(p).read_bytes(), DT)
        xyz = a["pos"][a["rgba"][:, 3] > 48]
        step = max(1, len(xyz) // n)
        parts.append(xyz[::step][:n].astype(np.float64))
    return np.concatenate(parts)


def frame_of(p):
    y0 = float(np.percentile(p[:, 1], 8))
    y1 = float(np.percentile(p[:, 1], 92))
    h = max(y1 - y0, 1e-3)
    med = np.median(p[:, [0, 2]], 0)
    q = np.empty_like(p)
    q[:, 0] = (p[:, 0] - med[0]) / h
    q[:, 1] = (p[:, 1] - y0) / h
    q[:, 2] = (p[:, 2] - med[1]) / h
    return q, med, y0, h


def walls(q):
    m = (q[:, 1] > 0.2) & (q[:, 1] < 0.8)
    return q[m] if m.sum() > 500 else q


def spin(q, deg, scale):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    o = np.empty_like(q)
    o[:, 0] = scale * (c * q[:, 0] + s * q[:, 2])
    o[:, 1] = scale * q[:, 1]
    o[:, 2] = scale * (-s * q[:, 0] + c * q[:, 2])
    return o


def occ(xz):
    h, _, _ = np.histogram2d(xz[:, 0], xz[:, 1], bins=N, range=[[-LIM, LIM], [-LIM, LIM]])
    return h >= 1


def edges(xz):
    """Occupied cells that touch an empty cell: the walls, not the filled floor."""
    h = occ(xz)
    e = h & ~binary_erosion(h)
    use = e if int(e.sum()) >= 40 else h
    return use.astype(np.float32)


def chamfer(src_xz, dist):
    h = edges(src_xz)
    if h.sum() < 10:
        return 99.0
    return float((dist * h).sum() / h.sum())


def search(src_w, ref_w):
    dist = distance_transform_edt(1.0 - edges(ref_w[:, [0, 2]]))
    best = None
    scales = (0.55, 0.7, 0.85, 1.0, 1.15, 1.35, 1.6, 2.0)
    for scale in scales:
        for deg in range(0, 360, 3):
            turned = spin(src_w, deg, scale)
            # one shift from the phase of the two maps, then a small local grid
            a = edges(turned[:, [0, 2]])
            b = edges(ref_w[:, [0, 2]])
            R = np.fft.fft2(b) * np.conj(np.fft.fft2(a))
            R /= np.maximum(np.abs(R), 1e-8)
            corr = np.fft.ifft2(R).real
            peaks = []
            flat = corr.ravel()
            for idx in np.argpartition(flat, -5)[-5:]:
                i, j = divmod(int(idx), N)
                if i > N // 2:
                    i -= N
                if j > N // 2:
                    j -= N
                peaks.append((i, j))
            cell = (2 * LIM) / N
            for i, j in peaks:
                for di in (-2, 0, 2):
                    for dj in (-2, 0, 2):
                        dx = (i + di) * cell
                        dz = (j + dj) * cell
                        moved = turned.copy()
                        moved[:, 0] += dx
                        moved[:, 2] += dz
                        score = chamfer(moved[:, [0, 2]], dist)
                        if best is None or score < best[0]:
                            best = (score, deg, scale, dx, dz)
    return best


def pose(src, ref, deg, scale, dx, dz, med_s, y0_s, h_s, med_r, y0_r, h_r):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    # normalized source is already / h_s and recentered; spin applies an extra scale
    k = scale * (h_r / h_s)
    R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    center_s = np.array([med_s[0], y0_s, med_s[1]])
    center_r = np.array([med_r[0] + dx * h_r, y0_r, med_r[1] + dz * h_r])
    T = np.eye(4)
    T[:3, :3] = k * R
    T[:3, 3] = center_r - (k * R) @ center_s
    return T


def move(T, x):
    return x @ T[:3, :3].T + T[:3, 3]


def draw(ref, src, path, title):
    panels = []
    for axes, label in (((0, 2), "top"), ((0, 1), "side")):
        both = np.concatenate([ref[:, list(axes)], src[:, list(axes)]])
        lo, hi = np.percentile(both, 2, 0), np.percentile(both, 98, 0)
        span = np.maximum(hi - lo, 1e-3)
        im = Image.new("RGB", (480, 500), (12, 14, 18))
        drw = ImageDraw.Draw(im)

        def pix(q):
            u = (q - lo) / span
            return np.c_[(u[:, 0] * 460 + 10).astype(int), ((1 - u[:, 1]) * 460 + 10).astype(int)]

        for x, y in pix(ref[:, list(axes)])[::2]:
            drw.point((int(x), int(y)), fill=(80, 140, 220))
        for x, y in pix(src[:, list(axes)])[::2]:
            drw.point((int(x), int(y)), fill=(240, 170, 60))
        drw.text((12, 478), label + " " + title, fill=(220, 220, 220))
        panels.append(im)
    out = Image.new("RGB", (960, 500), (12, 14, 18))
    out.paste(panels[0], (0, 0))
    out.paste(panels[1], (480, 0))
    out.save(path)


def main():
    ref = cloud([
        NOV / "viewer_data/splats/v1.splat",
        NOV / "viewer_data/splats/v4.splat",
    ], n=10000)
    ref_n, med_r, y0_r, h_r = frame_of(ref)
    jobs = {
        "scout": [ROOT / "lounge_scout/viewer_data/splats/v1.splat"],
        "december": [
            ROOT / "lounge_dec1/viewer_data/splats/v1.splat",
            ROOT / "lounge_dec1/viewer_data/splats/v2.splat",
            ROOT / "lounge_dec1/viewer_data/splats/v3.splat",
        ],
    }
    out = Path("/mnt/c/Users/ranji/152")
    for name, paths in jobs.items():
        src = cloud(paths, n=10000)
        src_n, med_s, y0_s, h_s = frame_of(src)
        score, deg, scale, dx, dz = search(walls(src_n), walls(ref_n))
        T = pose(src, ref, deg, scale, dx, dz, med_s, y0_s, h_s, med_r, y0_r, h_r)
        gap = np.linalg.norm(move(T, src[::6])[:, None] - ref[::8][None], axis=2).min(1)
        med = float(np.median(gap))
        print(f"{name}: chamfer {score:.2f} px, yaw {deg}, scale {scale}, gap {med:.2f} ({med/8.5372:.3f} rooms)")
        draw(ref[::2], move(T, src[::2]), out / f"_tmp_align2_{name}.png", name)
        blob = {"T": T.tolist(), "chamfer_px": round(score, 3), "yaw_deg": deg, "extra_scale": scale,
                "gap_rooms": round(med / 8.5372, 4)}
        (ROOT / "_exp" / f"align2_{name}.json").write_text(json.dumps(blob, indent=1))


if __name__ == "__main__":
    main()
