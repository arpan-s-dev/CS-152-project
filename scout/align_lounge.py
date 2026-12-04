#!/usr/bin/env python3
"""Put the other student-lounge renders into the November viewer frame.

The November model (student_lounge, four visits) stays where it is. The Room Scout
recording and the December walks are the same room, each in its own frame. This finds
one similarity for each of those frames (floor and ceiling set the scale, a yaw search
plus a shift sets the plan) and can write the moved splats onto the November timeline.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, "/mnt/c/Users/ranji/152")
from memories.geometry import quat_mul, rot_to_quat, similarity_parts

ROOT = Path("/root/cs152/work")
NOV = ROOT / "student_lounge"
DT = np.dtype([("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
LIM, N = 2.6, 160


def cloud(paths, n=16000):
    parts = []
    for p in paths:
        a = np.frombuffer(Path(p).read_bytes(), DT)
        xyz = a["pos"][a["rgba"][:, 3] > 48]
        step = max(1, len(xyz) // n)
        parts.append(xyz[::step][:n].astype(np.float64))
    return np.concatenate(parts)


def prep(p):
    y0 = float(np.percentile(p[:, 1], 4))
    h = float(np.percentile(p[:, 1], 96) - y0)
    h = max(h, 1e-3)
    med = np.median(p[:, [0, 2]], 0)
    q = np.empty_like(p)
    q[:, 0] = (p[:, 0] - med[0]) / h
    q[:, 1] = (p[:, 1] - y0) / h
    q[:, 2] = (p[:, 2] - med[1]) / h
    return q, med, y0, h


def rot_y(q, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    o = q.copy()
    o[:, 0] = c * q[:, 0] + s * q[:, 2]
    o[:, 2] = -s * q[:, 0] + c * q[:, 2]
    return o


def occupancy(xz):
    h, _, _ = np.histogram2d(xz[:, 0], xz[:, 1], bins=N, range=[[-LIM, LIM], [-LIM, LIM]])
    return (h >= 2).astype(np.float32)


def phase_shift(a, b):
    R = np.fft.fft2(a) * np.conj(np.fft.fft2(b))
    R /= np.maximum(np.abs(R), 1e-8)
    corr = np.fft.ifft2(R).real
    i, j = np.unravel_index(int(np.argmax(corr)), corr.shape)
    if i > N // 2:
        i -= N
    if j > N // 2:
        j -= N
    cell = (2 * LIM) / N
    return i * cell, j * cell


def iou(a, b):
    inter = np.minimum(a, b).sum()
    union = np.maximum(a, b).sum()
    return float(inter / max(union, 1))


def search(src_n, ref_n):
    ref_h = occupancy(ref_n[:, [0, 2]])
    best = None
    for deg in range(0, 360, 2):
        turned = rot_y(src_n, deg)
        dx, dz = phase_shift(ref_h, occupancy(turned[:, [0, 2]]))
        moved = turned.copy()
        moved[:, 0] += dx
        moved[:, 2] += dz
        score = iou(ref_h, occupancy(moved[:, [0, 2]]))
        if best is None or score > best[0]:
            best = (score, deg, dx, dz)
    score, deg, dx, dz = best
    fine = None
    for step in np.arange(deg - 3, deg + 3.01, 0.25):
        turned = rot_y(src_n, float(step))
        fdx, fdz = phase_shift(ref_h, occupancy(turned[:, [0, 2]]))
        moved = turned.copy()
        moved[:, 0] += fdx
        moved[:, 2] += fdz
        sc = iou(ref_h, occupancy(moved[:, [0, 2]]))
        if fine is None or sc > fine[0]:
            fine = (sc, float(step), fdx, fdz)
    return fine


def similarity(src, ref):
    src_n, med_s, y0_s, h_s = prep(src)
    ref_n, med_r, y0_r, h_r = prep(ref)
    score, deg, dx, dz = search(src_n, ref_n)
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    scale = h_r / h_s
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    center_s = np.array([med_s[0], y0_s, med_s[1]])
    center_r = np.array([med_r[0] + dx * h_r, y0_r, med_r[1] + dz * h_r])
    T = np.eye(4)
    T[:3, :3] = scale * R
    T[:3, 3] = center_r - scale * R @ center_s
    return T, {"score": round(score, 3), "yaw_deg": round(deg, 2), "scale": round(float(scale), 4),
               "src_height": round(h_s, 3), "ref_height": round(h_r, 3)}


def move(T, x):
    return x @ T[:3, :3].T + T[:3, 3]


def umeyama(a, b):
    ma, mb = a.mean(0), b.mean(0)
    U, S, Vt = np.linalg.svd((b - mb).T @ (a - ma) / len(a))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ D @ Vt
    scale = np.trace(np.diag(S) @ D) / max(((a - ma) ** 2).sum(1).mean(), 1e-12)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = scale * R, mb - scale * R @ ma
    return T


def nearest(a, b):
    d = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    j = d.argmin(1)
    return b[j], np.sqrt(d[np.arange(len(a)), j])


def tighten(T, src, ref):
    """Nearest-point similarity, rejected if it tips the room over."""
    s = src[:: max(1, len(src) // 3500)][:3500]
    r = ref[:: max(1, len(ref) // 3500)][:3500]
    cur = T.copy()
    dist = None
    for _ in range(10):
        moved = move(cur, s)
        match, dist = nearest(moved.astype(np.float32), r.astype(np.float32))
        keep = dist <= max(np.median(dist) * 2.2, 1e-4)
        if keep.sum() < 100:
            break
        step = umeyama(moved[keep], match[keep])
        trial = step @ cur  # keep this pose
        up = trial[:3, :3] @ np.array([0.0, 1.0, 0.0])
        up = up / np.linalg.norm(up)
        if up[1] < 0.95:
            print("tighten skipped, it tipped the room")
            return T, dist
        cur = trial
    return cur, dist


def draw(ref, src, path):
    def proj(p, axes):
        return p[:, axes]

    panels = []
    for axes, label in (((0, 2), "top"), ((0, 1), "side")):
        both = np.concatenate([proj(ref, axes), proj(src, axes)])
        lo, hi = np.percentile(both, 2, 0), np.percentile(both, 98, 0)
        span = np.maximum(hi - lo, 1e-3)

        def pix(q):
            u = (q - lo) / span
            return np.c_[(u[:, 0] * 460 + 10).astype(int), ((1 - u[:, 1]) * 460 + 10).astype(int)]

        im = Image.new("RGB", (480, 500), (12, 14, 18))
        dr = ImageDraw.Draw(im)
        for x, y in pix(proj(ref, axes))[::2]:
            dr.point((int(x), int(y)), fill=(80, 140, 220))
        for x, y in pix(proj(src, axes))[::2]:
            dr.point((int(x), int(y)), fill=(240, 170, 60))
        dr.text((12, 478), label, fill=(220, 220, 220))
        panels.append(im)
    out = Image.new("RGB", (960, 500), (12, 14, 18))
    out.paste(panels[0], (0, 0))
    out.paste(panels[1], (480, 0))
    out.save(path)


def report(name, T, info, src, ref, png):
    dist = np.linalg.norm(move(T, src[::8])[:, None] - ref[::12][None], axis=2).min(1)
    room = 8.5372
    med = float(np.median(dist))
    print(f"{name}: overlap {info['score']}, yaw {info['yaw_deg']} deg, scale {info['scale']}, "
          f"median gap {med:.2f} ({med / room:.3f} rooms)")
    draw(ref[::3], move(T, src[::3]), png)
    return med / room


def main():
    ref = cloud([
        NOV / "viewer_data/splats/v1.splat",
        NOV / "viewer_data/splats/v2.splat",
        NOV / "viewer_data/splats/v3.splat",
        NOV / "viewer_data/splats/v4.splat",
    ], n=8000)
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
        src = cloud(paths, n=12000)
        T, info = similarity(src, ref)
        T, dist = tighten(T, src, ref)
        if dist is not None:
            info["tighten_median"] = round(float(np.median(dist)), 3)
        gap = report(name, T, info, src, ref, out / f"_tmp_align_{name}.png")
        info["gap_rooms"] = round(gap, 4)
        blob = {"T": T.tolist(), **info}
        (ROOT / "_exp" / f"align_{name}.json").write_text(json.dumps(blob, indent=1))
        print(json.dumps(blob))


if __name__ == "__main__":
    main()
