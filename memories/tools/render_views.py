"""Render several visits of a place from the SAME cameras, with a depth map per render, for object detection.
The cameras are spots that every chosen visit filmed (flythrough.shared_spots), so each visit's 3D model is sharp in
every view and a difference between two renders is a difference in the room, not a smear.
Give the visits in date order: count_objects.py compares each visit with the next one.
Only one visit's model is on the GPU at a time, so many visits fit on an 8 GB card.
Runs inside gsplat's Python (torch + gsplat), like timelapse.py.

Usage (cwd = gsplat dir):
  python render_views.py <place work dir> <out dir> --visits v1,v2,v3 [--views 24] [--check]

--check only prints how many spots all the visits filmed, without loading any model or rendering.

Writes <visit>_<k>.png and <visit>_<k>.npy (depth along the viewing axis, in COLMAP world units) for every view k,
and views.json: {"width", "height", "focal", "room", "visits", "views": [{"k", "c2w"}]} (c2w in the COLMAP world)."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flythrough as FT  # noqa: E402  (also sets up gsplat's examples import path, through timelapse)
from datasets.colmap import Parser  # noqa: E402
from gsplat import rasterization  # noqa: E402

W, H, FOV_Y = 1280, 720, 62.0


def load_cams(work: Path, vid: str) -> dict:
    """A visit's cameras in the COLMAP world, and the scale between that world and the visit's model."""
    parser = Parser(data_dir=str(work / "dates" / vid), factor=2, normalize=True, test_every=8)
    return {"transform": parser.transform, "scale": float(np.linalg.norm(parser.transform[:3, 0])),
            "cams": np.array([FT.to_world(parser.transform, c) for c in parser.camtoworlds])}


def load_splats(work: Path, vid: str) -> dict:
    ckpt = sorted((work / "results" / vid / "ckpts").glob("ckpt_*_rank0.pt"))[-1]
    s = torch.load(ckpt, map_location="cuda", weights_only=False)["splats"]
    return {"means": s["means"], "quats": s["quats"], "scales": torch.exp(s["scales"]),
            "opacities": torch.sigmoid(s["opacities"]), "colors": torch.cat([s["sh0"], s["shN"]], 1)}


@torch.no_grad()
def render(g: dict, m: dict, c2w_world: np.ndarray, K: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """RGB (H x W x 3, 0..1) and depth in COLMAP world units (H x W) from one visit's model."""
    c2w = torch.tensor(FT.TL.to_visit_space(g["transform"], c2w_world), dtype=torch.float32, device="cuda")
    out, _, _ = rasterization(m["means"], m["quats"], m["scales"], m["opacities"], m["colors"],
                              torch.linalg.inv(c2w)[None], K, W, H, sh_degree=3, near_plane=0.01, far_plane=1e10,
                              render_mode="RGB+ED")
    rgb = out[0, ..., :3].clamp(0, 1).cpu().numpy()
    depth = out[0, ..., 3].cpu().numpy() / g["scale"]      # visit space is the world scaled by `scale`
    return rgb, depth


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--visits", required=True, help="comma-separated visit ids in date order, e.g. v1,v2,v3")
    ap.add_argument("--views", type=int, default=24)
    ap.add_argument("--check", action="store_true", help="only print how many spots all the visits filmed")
    a = ap.parse_args()
    ids = [v.strip() for v in a.visits.split(",")]

    visits = [load_cams(a.work, v) for v in ids]
    cams = [g["cams"] for g in visits]
    allpos = np.concatenate(cams)[:, :3, 3]
    allpos = allpos[:: max(1, len(allpos) // 600)]
    room = float(np.percentile(np.linalg.norm(allpos[:, None] - allpos[None], axis=2), 90)) or 1.0
    up = -np.mean([c[:, :3, 1].mean(0) for c in cams], axis=0)
    up /= np.linalg.norm(up)
    ref = int(np.argmin([len(c) for c in cams]))
    shared = FT.shared_spots(cams, ref, room)
    level = [i for i in shared if abs(cams[ref][i][:3, 2] @ up) < 0.3]
    print(f"{ids}: {len(shared)} shared spots, {len(level)} of them level (cameras from {ids[ref]})", flush=True)
    if a.check:
        return
    cand = np.array(level if len(level) >= a.views else shared, dtype=int)
    if len(cand) == 0:
        raise SystemExit("these visits filmed no spot in common")
    picks = [int(cand[i]) for i in FT.spread(cams[ref][cand][:, :3, 3], a.views)]

    a.out.mkdir(parents=True, exist_ok=True)
    focal = (H / 2) / math.tan(math.radians(FOV_Y) / 2)
    K = torch.tensor([[focal, 0, W / 2], [0, focal, H / 2], [0, 0, 1]], dtype=torch.float32, device="cuda")[None]
    for vid, g in zip(ids, visits):                        # one model on the GPU at a time
        m = load_splats(a.work, vid)
        for k, i in enumerate(picks):
            rgb, depth = render(g, m, cams[ref][i], K)
            Image.fromarray((rgb * 255).astype(np.uint8)).save(a.out / f"{vid}_{k:02d}.png")
            np.save(a.out / f"{vid}_{k:02d}.npy", depth.astype(np.float32))
        del m
        torch.cuda.empty_cache()
        print(f"{vid}: {len(picks)} views", flush=True)
    views = [{"k": k, "c2w": cams[ref][i].round(6).tolist()} for k, i in enumerate(picks)]
    (a.out / "views.json").write_text(json.dumps({"width": W, "height": H, "focal": focal, "room": room,
                                                  "visits": ids, "shared_spots": len(shared), "views": views}))
    print(f"{len(views)} views x {len(ids)} visits ({len(shared)} shared spots) -> {a.out}")


if __name__ == "__main__":
    main()
