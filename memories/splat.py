"""Gaussian splats as plain arrays, and pure functions on them:
  - move a trained splat model into the shared viewer space (a similarity transform),
  - drop near-invisible splats,
  - encode to the compact .splat format (32 bytes per splat) that browsers load quickly."""
from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np

from .geometry import quat_mul, rot_to_quat, similarity_parts

SH_C0 = 0.28209479177387814          # zeroth spherical-harmonic constant: colour = 0.5 + SH_C0 * dc


class Splats(NamedTuple):
    means: np.ndarray       # (N, 3)
    quats: np.ndarray       # (N, 4) w, x, y, z (not necessarily normalised)
    log_scales: np.ndarray  # (N, 3)
    opacity_logits: np.ndarray  # (N,)
    sh_dc: np.ndarray       # (N, 3) zeroth-order colour coefficients


def transform(M: np.ndarray, s: Splats) -> Splats:
    """Apply a 4x4 similarity (scale * rotation, translation) to every splat."""
    k, R, t = similarity_parts(M)
    qR = rot_to_quat(R)
    q = s.quats / np.linalg.norm(s.quats, axis=1, keepdims=True)
    return s._replace(means=s.means @ (k * R).T + t,
                      quats=quat_mul(np.broadcast_to(qR, q.shape), q),
                      log_scales=s.log_scales + np.log(k))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def keep(s: Splats, mask: np.ndarray) -> Splats:
    return Splats(*(a[mask] for a in s))


def prune(s: Splats, min_opacity: float = 0.02, max_scale: float | None = None) -> Splats:
    """Drop splats that are almost transparent, or (optionally) absurdly large floaters."""
    m = sigmoid(s.opacity_logits) >= min_opacity
    if max_scale is not None:
        m &= np.exp(s.log_scales).max(1) <= max_scale
    return keep(s, m)


def floater_mask(pos: np.ndarray, scales: np.ndarray, alpha: np.ndarray, cams: np.ndarray, room: float,
                 min_alpha: float = 0.02, max_elongation: float = 10.0, needle_len: float = 0.01,
                 max_cam_dist: float = 2.0) -> tuple[np.ndarray, dict]:
    """Which splats to KEEP. Floaters are what make a splat scene streaky away from the filmed path:
      - haze:    nearly transparent splats (alpha < min_alpha)
      - needles: long thin splats (longest axis > max_elongation x the middle one, and longer than
                 needle_len x room). They line up with the viewing rays: a dot from the filmed view, a streak
                 from the side.
      - strays:  splats farther than max_cam_dist x room from every camera of that visit.
    scales are linear (not log); cams are camera centres; room is the camera spread (90th pct distance) of ALL
    visits - one visit's cameras can sit close together while its walls are far away.
    Defaults are measured (kitchen visit 1, held-out PSNR 32.47 dB with no cleanup): alpha<0.02 costs 0.05 dB,
    needles 10x/1% 0.21 dB, strays 0.07 dB. Stricter settings (alpha<0.06 or needles 6x/0.5%) cost 1.7 dB each."""
    r = floater_rules(pos, scales, alpha, cams, room, min_alpha, max_elongation, needle_len, max_cam_dist)
    haze, needle, stray = r["haze"], r["needles"], r["strays"]
    keep = ~(haze | needle | stray)
    return keep, {"haze": int(haze.sum()), "needles": int((needle & ~haze).sum()),
                  "strays": int((stray & ~haze & ~needle).sum()), "kept": int(keep.sum())}


def floater_rules(pos: np.ndarray, scales: np.ndarray, alpha: np.ndarray, cams: np.ndarray, room: float,
                  min_alpha: float = 0.02, max_elongation: float = 10.0, needle_len: float = 0.01,
                  max_cam_dist: float = 2.0) -> dict[str, np.ndarray]:
    """Each floater rule's REMOVE mask, in the order they are tried (see floater_mask for what they mean)."""
    s = np.sort(scales, axis=1)
    d = np.full(len(pos), np.inf)
    for chunk in np.array_split(np.arange(len(pos)), max(1, len(pos) // 50_000)):   # memory-flat nearest camera
        d[chunk] = np.min(np.linalg.norm(pos[chunk, None] - cams[None], axis=2), axis=1)
    return {"haze": alpha < min_alpha,
            "needles": (s[:, 2] > max_elongation * np.maximum(s[:, 1], 1e-12)) & (s[:, 2] > needle_len * room),
            "strays": d > max_cam_dist * room}


def choose_rules(rules: dict[str, np.ndarray], psnr: Callable[[np.ndarray | None], float],
                 budget_db: float = 0.3) -> tuple[np.ndarray, dict]:
    """Measured cleanup: try the rules one at a time and keep each only while the total loss on the held-out
    frames stays within budget_db. psnr(keep_mask) renders those frames with only the kept splats (None = all).
    Why: fixed thresholds were nearly free on the kitchen (-0.33 dB) but cost the desk scene 15 dB, because there
    the background walls sit far from the cameras and the 'strays' rule deleted them. Each visit now decides."""
    n = len(next(iter(rules.values())))
    before = psnr(None)
    kept, now, report = np.ones(n, bool), before, {}
    for name, remove in rules.items():
        trial = kept & ~remove
        p = psnr(trial)
        used = bool(before - p <= budget_db)
        report[name] = {"would_remove": int((kept & remove).sum()), "psnr": round(p, 2), "used": used}
        if used:
            kept, now = trial, p
    return kept, {"psnr_before": round(before, 2), "psnr_after": round(now, 2), "rules": report,
                  "kept": int(kept.sum())}


def clean(s: Splats, cams: np.ndarray, room: float, **kw) -> tuple[Splats, dict]:
    keep_, stats = floater_mask(s.means, np.exp(s.log_scales), sigmoid(s.opacity_logits), cams, room, **kw)
    return keep(s, keep_), stats


SPLAT_DTYPE = np.dtype([("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])


def encode(s: Splats) -> bytes:
    """antimatter15 .splat layout; biggest, most opaque splats first (helps progressive loading)."""
    importance = np.exp(s.log_scales.sum(1)) * sigmoid(s.opacity_logits)
    order = np.argsort(-importance, kind="stable")
    rgb = np.clip((0.5 + SH_C0 * s.sh_dc) * 255, 0, 255)
    alpha = np.clip(sigmoid(s.opacity_logits) * 255, 0, 255)
    q = s.quats / np.linalg.norm(s.quats, axis=1, keepdims=True)
    out = np.empty(len(order), SPLAT_DTYPE)
    out["pos"] = s.means[order]
    out["scale"] = np.exp(s.log_scales[order])
    out["rgba"] = np.c_[rgb[order], alpha[order]].astype(np.uint8)
    out["rot"] = np.clip(q[order] * 128 + 128, 0, 255).astype(np.uint8)
    return out.tobytes()


def decode(buf: bytes) -> np.ndarray:
    return np.frombuffer(buf, SPLAT_DTYPE)


def encode_points(xyz: np.ndarray, rgb: np.ndarray) -> bytes:
    """Fast-preview point cloud for the viewer: all float32 positions, then all uint8 colours."""
    return np.ascontiguousarray(xyz, "<f4").tobytes() + np.ascontiguousarray(rgb, np.uint8).tobytes()
