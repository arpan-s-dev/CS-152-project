"""Choose the stretches of a filmed walk that the place's splat renders well, and save them as the demo walk.

Every filmed frame is rendered from its own camera and compared with the photo (PSNR). A frame joins the walk when
the render is sharp there, the phone was held level, and the view is not a close-up. The chosen frames, in filming
order, go to viewer_data/walk.json in the viewer frame; the viewer's guided tour glides along them instead of the
raw path. Runs inside gsplat's Python (torch + gsplat), like render_views.py.

Usage (cwd = gsplat dir):
  python good_walk.py <place work dir> [--visit v1] [--lens s0m] [--min-psnr 0] [--min-depth 0.12] [--fov 75]

Scores are cached in <work>/walk_scores.json, so changing the thresholds needs no GPU."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def score(work: Path, visit: str) -> list[dict]:
    """PSNR and middle-of-view depth for every filmed frame, with its camera in the viewer frame."""
    import torch
    from PIL import Image
    import flythrough as FT  # noqa: F401  (sets up gsplat's examples import path)
    from datasets.colmap import Parser
    from gsplat import rasterization

    parser = Parser(data_dir=str(work / "dates" / visit), factor=2, normalize=True, test_every=8)
    ckpt = sorted((work / "results" / visit / "ckpts").glob("ckpt_*_rank0.pt"))[-1]
    s = torch.load(ckpt, map_location="cuda", weights_only=False)["splats"]
    g = [s["means"], s["quats"], torch.exp(s["scales"]), torch.sigmoid(s["opacities"]), torch.cat([s["sh0"], s["shN"]], 1)]
    scale = float(np.linalg.norm(parser.transform[:3, 0]))
    M = np.array(json.loads((work / "viewer_frame.json").read_text()))
    vscale = float(np.linalg.norm(M[:3, 0]))
    rows = []
    for i, name in enumerate(parser.image_names):
        cid = parser.camera_ids[i]
        w, h = parser.imsize_dict[cid]
        W, H = w // 2, h // 2                                 # half the training size is enough to rank frames
        K = parser.Ks_dict[cid].copy()
        K[:2] /= 2
        c2w = torch.tensor(parser.camtoworlds[i], dtype=torch.float32, device="cuda")
        with torch.no_grad():
            out, _, _ = rasterization(*g, torch.linalg.inv(c2w)[None],
                                      torch.tensor(K, dtype=torch.float32, device="cuda")[None], W, H,
                                      sh_degree=3, render_mode="RGB+ED")
        rgb = out[0, ..., :3].clamp(0, 1).cpu().numpy()
        depth = out[0, ..., 3].cpu().numpy() / scale * vscale          # viewer units
        ref = np.asarray(Image.open(parser.image_paths[i]).convert("RGB").resize((W, H)), dtype=np.float32) / 255
        mse = float(np.mean((rgb - ref) ** 2))
        mid = depth[H // 4: 3 * H // 4, W // 4: 3 * W // 4]
        mid = mid[np.isfinite(mid) & (mid > 0)]
        world = FT.to_world(parser.transform, parser.camtoworlds[i])
        v = M @ world
        fwd = v[:3, 2] / np.linalg.norm(v[:3, 2])
        rows.append({"name": name, "psnr": round(-10 * np.log10(max(mse, 1e-10)), 2),
                     "depth": round(float(np.median(mid)) if mid.size else 0.0, 3),
                     "cam": [round(float(x), 3) for x in [*v[:3, 3], *fwd]]})
    return rows


def runs(ok: np.ndarray, min_len: int, max_gap: int) -> list[tuple[int, int]]:
    """Index ranges [a, b) where ok holds, joining gaps up to max_gap and keeping runs of at least min_len."""
    idx = np.flatnonzero(ok)
    out: list[list[int]] = []
    for i in idx:
        if out and i - out[-1][1] <= max_gap:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    return [(a, b) for a, b in out if b - a >= min_len]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("--visit", default="v1")
    ap.add_argument("--lens", default="s0m", help="frame name prefix of the lens to walk with")
    ap.add_argument("--min-psnr", type=float, default=0, help="0 = the median of this lens")
    ap.add_argument("--min-depth", type=float, default=0.16, help="middle of the view at least this far, in rooms")
    ap.add_argument("--skip", default="", help="frame ranges to leave out, e.g. 840-880 (people in view)")
    ap.add_argument("--people", type=Path, help="detect_frames.py output with --vocab person: leave those views out")
    ap.add_argument("--person-px", type=float, default=150, help="only people at least this tall (pixels) count")
    ap.add_argument("--fov", type=float, default=75)
    a = ap.parse_args()

    cache = a.work / "walk_scores.json"
    if not cache.is_file():
        cache.write_text(json.dumps(score(a.work, a.visit)))
    rows = [r for r in json.loads(cache.read_text()) if r["name"].startswith(a.lens)]
    scene = json.loads((a.work / "viewer_data" / "scene.json").read_text())
    room = scene["room_scale"]

    psnr = np.array([r["psnr"] for r in rows])
    smooth = np.convolve(psnr, np.ones(9) / 9, mode="same")
    depth = np.array([r["depth"] for r in rows])
    cam = np.array([r["cam"] for r in rows])
    floor = a.min_psnr or float(np.median(smooth))
    ok = (smooth >= floor) & (np.abs(cam[:, 4]) < 0.35) & (depth >= a.min_depth * room)
    for part in filter(None, a.skip.split(",")):
        s, e = (int(x) for x in part.split("-"))
        ok[s:e + 1] = False
    if a.people:                       # no faces in the tour: drop views with a person big enough to recognise
        dets = [json.loads(x) for x in a.people.read_text().splitlines() if x.strip()]
        seen = {d["frame"] for d in dets if d["label"] == "person" and d["score"] >= 0.35
                and d["box"][3] - d["box"][1] >= a.person_px}
        for i, r in enumerate(rows):
            if r["name"] in seen:
                ok[max(0, i - 8): i + 9] = False                    # and the frames around it, as the phone turns
        print(f"{sum(r['name'] in seen for r in rows)} frames show a person")
    keep = runs(ok, min_len=30, max_gap=4)
    print(f"{len(rows)} frames, PSNR median {np.median(psnr):.1f} dB, floor {floor:.1f} dB, "
          f"depth median {np.median(depth):.2f} (room {room:.2f}), {ok.sum()} good frames")
    for s, e in keep:
        print(f"  frames {s}..{e}: {e - s} frames, {smooth[s:e].mean():.1f} dB")
    if not keep:
        raise SystemExit("no stretch is good enough; lower --min-psnr or --min-depth")

    known = np.array(scene["dates"][0]["cameras"])[:, :3]            # check: the scene's cameras are the same frame
    err = np.median(np.min(np.linalg.norm(known[:, None] - cam[None, :, :3], axis=2), axis=1))
    print(f"scene cameras match these to {err:.3f} viewer units (median)")

    chosen = [i for s, e in keep for i in range(s, e)]
    wide = max(chosen, key=lambda i: depth[i])                     # the widest sharp view, for the overview
    walk = {"fov_y": a.fov, "lens": a.lens, "min_psnr": round(floor, 2), "overview": rows[wide]["cam"],
            "segments": [], "cameras": []}
    for s, e in keep:
        walk["segments"].append([len(walk["cameras"]), len(walk["cameras"]) + len(range(s, e, 2))])
        walk["cameras"] += [rows[i]["cam"] for i in range(s, e, 2)]
    (a.work / "viewer_data" / "walk.json").write_text(json.dumps(walk))
    print(f"walk.json: {len(walk['cameras'])} cameras in {len(keep)} stretches")


if __name__ == "__main__":
    main()
