"""Runs inside gsplat's own Python (it needs torch + gsplat). Loads one visit's trained splats, removes floaters,
measures what that costs on the held-out frames, moves the splats from gsplat's normalised space into the shared
viewer space, and writes a compact .splat file. All the maths is in memories/splat.py (pure numpy, unit-tested).

Usage (cwd = gsplat dir):
  python export_splat.py <scene_dir> <ckpt.pt> <viewer_frame.json> <out.splat> <factor> <room_scale>"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))          # the project (memories.splat)
sys.path.insert(0, os.path.join(os.getcwd(), "examples"))             # gsplat's examples (datasets.colmap)
from datasets.colmap import Dataset, Parser                            # noqa: E402
from gsplat import rasterization                                       # noqa: E402
from memories.splat import Splats, choose_rules, encode, floater_rules, keep, sigmoid, transform  # noqa: E402

scene, ckpt, frame_json, out, factor, room = sys.argv[1:7]
room = float(room)
parser = Parser(data_dir=scene, factor=int(factor), normalize=True, test_every=8)   # same as the trainer
s = torch.load(ckpt, map_location="cpu", weights_only=False)["splats"]
f64 = lambda k: s[k].detach().numpy().astype(np.float64)
splats = Splats(f64("means"), f64("quats"), f64("scales"), f64("opacities"), f64("sh0")[:, 0, :])
M = np.array(json.load(open(frame_json))) @ np.linalg.inv(parser.transform)      # normalised -> shared -> viewer
viewer = transform(M, splats)
cams = (M @ parser.camtoworlds)[:, :3, 3]                                          # this visit's cameras, viewer space
rules = floater_rules(viewer.means, np.exp(viewer.log_scales), sigmoid(viewer.opacity_logits), cams, room)


def held_out_psnr(keep_mask: np.ndarray | None) -> float:
    """Average PSNR on the frames the trainer held out (every 8th), rendering exactly like its evaluation."""
    dev = "cuda"
    sel = slice(None) if keep_mask is None else torch.from_numpy(keep_mask)
    g = {k: v[sel].to(dev) for k, v in s.items()}
    colors = torch.cat([g["sh0"], g["shN"]], 1)
    scores = []
    for item in Dataset(parser, split="val"):
        K = item["K"].to(dev)[None]
        gt = item["image"].to(dev)[None] / 255.0
        h, w = gt.shape[1:3]
        with torch.no_grad():
            img, _, _ = rasterization(g["means"], g["quats"], torch.exp(g["scales"]), torch.sigmoid(g["opacities"]),
                                      colors, torch.linalg.inv(item["camtoworld"].to(dev))[None], K, w, h,
                                      sh_degree=3, near_plane=0.01, far_plane=1e10)
        mse = torch.mean((img.clamp(0, 1) - gt) ** 2)
        scores.append(float(-10 * torch.log10(mse)))
    return float(np.mean(scores)) if scores else float("nan")


try:                                      # keep each cleanup rule only if it costs <= 0.3 dB on held-out frames
    mask, stats = choose_rules(rules, held_out_psnr, budget_db=0.3)
except Exception as e:                    # cannot measure -> cannot prove a rule is safe -> keep every splat
    mask = np.ones(len(viewer.means), bool)
    stats = {"psnr_error": f"{type(e).__name__}: {e}", "rules": {k: {"used": False} for k in rules}}
data = encode(keep(viewer, mask))
Path(out).parent.mkdir(parents=True, exist_ok=True)
Path(out).write_bytes(data)
stats |= {"n_splats": int(mask.sum()), "removed": int((~mask).sum()), "mb": round(len(data) / 1e6, 1)}
Path(out + ".json").write_text(json.dumps(stats))
print(json.dumps(stats))
