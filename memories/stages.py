"""The pipeline stages. Each stage is a function  Build -> Result[Build]:
it reads the immutable Build record, runs its tools through the effects shell, and returns a NEW record.

Stages are memoised: each one hashes its inputs together with the previous stage's hash (a hash chain), and is
skipped when an identical run already finished. Re-running after changing only the clips is therefore instant."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
from PIL import Image

from . import effects as fx
from .colmap_io import (Camera, parse_cameras, parse_image_cameras, parse_image_ids, parse_images, parse_points,
                        write_cameras, write_images)
from .config import PROJECT, Config
from .facts import facts_for
from .fp import Err, Ok, Result, attempt, bind, fmap, traverse
from .frames import FrameRef, display_size, fps_of, frame_refs, pick_sharpest, sharpness, walk_key
from .geometry import apply, backproject, choose_pairs, fov_y_deg, room_scale, viewer_frame
from .model import Capture, Clip, Manifest, Walk, stamp
from .scene import overview_frame, scene_dict, thumb_frame
from .splat import encode_points

COLMAP_ENV = {"QT_QPA_PLATFORM": "offscreen"}


@dataclass(frozen=True)
class Build:
    manifest: Manifest
    cfg: Config
    frames: tuple[FrameRef, ...] = ()
    fp: str = ""                                   # hash chain of everything that went into the outputs so far
    log: Callable[[str], None] = print


class Paths(NamedTuple):
    root: Path
    frames: Path
    da3s: Path
    colmap: Path
    dates: Path
    results: Path
    data: Path          # what the viewer loads (served at /data/<place>/)
    logs: Path
    stamps: Path


def paths(b: Build) -> Paths:
    root = b.cfg.work_root / b.manifest.place
    return Paths(root, root / "frames", root / "da3s", root / "colmap", root / "dates", root / "results",
                 root / "viewer_data", root / "logs", root / "stamps")


def fingerprint(*parts: object) -> str:
    return hashlib.sha1(json.dumps(parts, default=str, sort_keys=True).encode()).hexdigest()[:16]


def memoised(name: str, params: Callable[[Build], object], body: Callable[[Build], Result[Build]],
             restore: Callable[[Build], Build] = lambda b: b) -> Callable[[Build], Result[Build]]:
    """Wrap a stage so it is skipped when its inputs (and every earlier stage's inputs) are unchanged."""
    def stage(b: Build) -> Result[Build]:
        fp = fingerprint(b.fp, name, params(b))
        done = paths(b).stamps / f"{name}.json"
        if (fx.read_json(done) or {}).get("fp") == fp:
            b.log(f"  cached: inputs unchanged since {time.ctime((fx.read_json(done) or {}).get('time', 0))}")
            return Ok(replace(restore(b), fp=fp))
        return fmap(body(replace(b, fp=fp)),
                    lambda nb: (fx.write_atomic(done, json.dumps({"fp": fp, "time": time.time()})), nb)[1])
    return stage


# ---------- shared readers ------------------------------------------------------------------------------------
def da3_poses(b: Build) -> np.ndarray:
    return np.loadtxt(paths(b).da3s / "camera_poses.txt").reshape(-1, 4, 4)


def frame_names(b: Build) -> list[str]:
    return sorted(f.name for f in b.frames)


def walk_keys(b: Build) -> list[str]:
    return [f"{c.id}/{w.id}" if w.id else c.id for c in b.manifest.captures for w in c.walks]


def refined_poses(b: Build) -> dict[str, np.ndarray] | None:
    p = paths(b).colmap / "final_txt" / "images.txt"
    return parse_images(p.read_text()) if p.exists() else None


def load_frames(b: Build) -> Build:
    refs = tuple(FrameRef(**d) for d in fx.read_json(paths(b).root / "frames.json", []))
    return replace(b, frames=refs)


def viewer_M(b: Build) -> np.ndarray:
    return np.array(fx.read_json(paths(b).root / "viewer_frame.json"))


# ---------- 1. keyframes ----------------------------------------------------------------------------------------
def _extract_one(b: Build, order: int, cap: Capture, k: int, walk: Walk) -> Result[tuple[FrameRef, ...]]:
    cfg, out = b.cfg, paths(b).frames
    number, label = (k, f"{cap.id}/{walk.id}") if len(cap.walks) > 1 else (None, cap.id)

    def go(stream: dict) -> tuple[FrameRef, ...]:
        src_fps, (W, H) = fps_of(stream), display_size(stream, cfg.frame_long_side)
        sw = cfg.score_width
        sh = int(round(H * sw / W / 2)) * 2
        scored = ((i, sharpness(g)) for i, g in enumerate(fx.raw_frames(cfg.ffmpeg, walk.video, sw, sh, gray=True)))
        refs = frame_refs(order, cap.id, pick_sharpest(scored, src_fps, b.manifest.target_fps), src_fps, number,
                          walk.id)
        wanted = {r.index: r.name for r in refs}
        saved = 0
        for i, img in enumerate(fx.raw_frames(cfg.ffmpeg, walk.video, W, H, gray=False)):
            if i in wanted:
                fx.save_jpeg(img, out / wanted[i])
                saved += 1
            if saved == len(wanted):
                break
        if saved != len(wanted):
            raise RuntimeError(f"{label}: second decode gave {saved} of {len(wanted)} keyframes")
        b.log(f"  {label} ({stamp(cap.when)}): {len(refs)} keyframes, {src_fps:.0f} fps source, saved at {W}x{H}")
        return refs
    return bind(fx.probe(cfg.ffprobe, walk.video), attempt("extract", go))


def same_frame_size(sizes: dict[str, tuple[int, int]]) -> Result[dict]:
    """DA3-Streaming batches frames, so every visit must give the same frame size (orientation and aspect)."""
    if len(set(sizes.values())) <= 1:
        return Ok(sizes)
    listed = ", ".join(f"{k} {w}x{h}" for k, (w, h) in sizes.items())
    return Err("extract", f"visits have different frame sizes ({listed}); film every visit in the same "
                          "orientation and aspect ratio (e.g. all portrait 16:9)")


def _extract(b: Build) -> Result[Build]:
    P = paths(b)
    shutil.rmtree(P.frames, ignore_errors=True)
    P.frames.mkdir(parents=True)

    def done(per_walk: tuple) -> Result[Build]:
        refs = tuple(sorted((r for rs in per_walk for r in rs), key=lambda r: r.name))
        first = {walk_key(rs[0]): Image.open(P.frames / rs[0].name).size for rs in per_walk if rs}
        fx.write_atomic(P.root / "frames.json", json.dumps([asdict(r) for r in refs]))
        return fmap(same_frame_size(first), lambda _: replace(b, frames=refs))
    jobs = [(i, c, k, w) for i, c in enumerate(b.manifest.captures) for k, w in enumerate(c.walks)]
    return bind(traverse(lambda j: _extract_one(b, *j), jobs), done)


def _video_ids(b: Build) -> list:
    st = lambda p: (Path(p).stat().st_size, int(Path(p).stat().st_mtime)) if Path(p).exists() else None
    return [(c.id, stamp(c.when), w.video, st(w.video)) if len(c.walks) == 1 else
            (c.id, stamp(c.when), w.id, w.video, st(w.video)) for c in b.manifest.captures for w in c.walks]


extract = memoised("extract", lambda b: (_video_ids(b), b.manifest.target_fps, b.cfg.frame_long_side,
                                         b.cfg.score_width), _extract, load_frames)


# ---------- 2. fast model: DA3-Streaming (all dates in one run -> one shared space) -----------------------------
def _fast_points(b: Build, M: np.ndarray, cap: Capture, limit: int = 300_000) -> tuple[np.ndarray, np.ndarray]:
    P, names = paths(b), frame_names(b)
    idx = [i for i, n in enumerate(names) if n in {f.name for f in b.frames if f.capture == cap.id}][::2]
    T = da3_poses(b)

    def one(i: int) -> tuple[np.ndarray, np.ndarray]:
        d = np.load(P.da3s / "results_output" / f"frame_{i}.npz")
        return backproject(d["depth"].squeeze(), d["conf"].squeeze(), d["intrinsics"], d["image"], T[i])
    parts = [one(i) for i in idx]
    xyz, rgb = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    pick = np.random.default_rng(0).choice(len(xyz), min(limit, len(xyz)), replace=False)
    return (xyz[pick] @ M[:3, :3].T + M[:3, 3]).astype(np.float32), rgb[pick].astype(np.uint8)


def _fast(b: Build) -> Result[Build]:
    cfg, P = b.cfg, paths(b)
    if b.manifest.poses == "sfm":
        b.log("  skipped: this place finds its cameras from image matches")
        return Ok(b)
    shutil.rmtree(P.da3s, ignore_errors=True)
    ran = fx.run([cfg.da3_python, "da3_streaming.py", "--image_dir", P.frames, "--config", cfg.da3_config,
                  "--output_dir", P.da3s], P.logs / "fast_da3s.log", "fast", cwd=cfg.da3_dir / "da3_streaming")

    def after(_: Path) -> Build:
        T = da3_poses(b)
        if len(T) != len(b.frames):
            raise RuntimeError(f"DA3-Streaming returned {len(T)} poses for {len(b.frames)} frames")
        M = viewer_frame(T)
        fx.write_atomic(P.root / "viewer_frame.json", json.dumps(M.tolist()))
        for cap in b.manifest.captures:
            xyz, rgb = _fast_points(b, M, cap)
            fx.write_atomic(P.data / "points" / f"{cap.id}.bin", encode_points(xyz, rgb))
        b.log(f"  {len(T)} cameras in one shared space; fast point clouds written")
        return b
    return bind(ran, attempt("fast", after))


fast = memoised("fast", lambda b: b.cfg.da3_config if b.manifest.poses == "da3" else "sfm", _fast)


# ---------- 3. COLMAP features + matching of pairs chosen from the shared poses ---------------------------------
def _match(b: Build) -> Result[Build]:
    cfg, P = b.cfg, paths(b)
    db = P.colmap / "database.db"
    shutil.rmtree(P.colmap, ignore_errors=True)
    P.colmap.mkdir(parents=True)
    names = frame_names(b)
    by_name = {f.name: f for f in b.frames}

    def write_pairs(_: Path) -> Result[Path]:
        pairs = choose_pairs(da3_poses(b), [by_name[n].capture for n in names])
        cross = sum(by_name[names[i]].capture != by_name[names[j]].capture for i, j in pairs)
        b.log(f"  {len(pairs)} image pairs to match ({cross} across dates)")
        fx.write_atomic(P.colmap / "pairs.txt", "".join(f"{names[i]} {names[j]}\n" for i, j in pairs))
        return Ok(P.colmap / "pairs.txt")

    def features(key: str) -> Result[Path]:
        """One extraction run per walk -> one COLMAP camera per walk (walks may use different lenses/phones)."""
        tag = key.replace("/", "_")
        lst = P.colmap / f"images_{tag}.txt"
        fx.write_atomic(lst, "".join(n + "\n" for n in names if walk_key(by_name[n]) == key))
        return fx.run([cfg.colmap, "feature_extractor", "--database_path", db, "--image_path", P.frames,
                       "--image_list_path", lst, "--ImageReader.single_camera", "1",
                       "--ImageReader.camera_model", "SIMPLE_RADIAL",
                       "--SiftExtraction.use_gpu", "0", "--SiftExtraction.num_threads", str(cfg.threads)],
                      P.logs / f"colmap_features_{tag}.log", "match", env=COLMAP_ENV)

    steps = bind(bind(traverse(features, walk_keys(b)), write_pairs),
                 lambda pairs: fx.run([cfg.colmap, "matches_importer", "--database_path", db,
                                       "--match_list_path", pairs, "--match_type", "pairs",
                                       "--SiftMatching.use_gpu", "0", "--SiftMatching.num_threads", str(cfg.threads)],
                                      P.logs / "colmap_matching.log", "match", env=COLMAP_ENV))
    return fmap(steps, lambda _: b)


def _match_sfm(b: Build) -> Result[Build]:
    """poses "sfm": features with each walk's known lens, then every frame scored against every other on the GPU."""
    cfg, P = b.cfg, paths(b)
    db, pairs = P.colmap / "database.db", P.colmap / "pairs.txt"
    shutil.rmtree(P.colmap, ignore_errors=True)
    P.colmap.mkdir(parents=True)
    by_name = {f.name: f for f in b.frames}
    focal = {f"{c.id}/{w.id}" if w.id else c.id: w.focal for c in b.manifest.captures for w in c.walks}

    def features(key: str) -> Result[Path]:
        mine = [n for n in frame_names(b) if walk_key(by_name[n]) == key]
        W, H = Image.open(P.frames / mine[0]).size
        tag = key.replace("/", "_")
        lst = fx.write_atomic(P.colmap / f"images_{tag}.txt", "".join(n + "\n" for n in mine))
        lens = ["--ImageReader.camera_params", f"{focal[key] * max(W, H):.1f},{W / 2},{H / 2},0"] if focal[key] else []
        return fx.run([cfg.colmap, "feature_extractor", "--database_path", db, "--image_path", P.frames,
                       "--image_list_path", lst, "--ImageReader.single_camera", "1",
                       "--ImageReader.camera_model", "SIMPLE_RADIAL", *lens, "--SiftExtraction.use_gpu", "0",
                       "--SiftExtraction.num_threads", str(min(cfg.threads, 6)),     # ~0.5 GB of RAM per thread
                       "--SiftExtraction.peak_threshold", str(cfg.sift_peak),
                       "--SiftExtraction.max_num_features", str(cfg.sift_features)],
                      P.logs / f"colmap_features_{tag}.log", "match", env=COLMAP_ENV)

    def match_all(_: object) -> Result[Path]:
        return fx.run([cfg.gsplat_python, PROJECT / "memories" / "tools" / "match_gpu.py", db, pairs],
                      P.logs / "match_gpu.log", "match", cwd=cfg.gsplat_dir)

    def verify(_: object) -> Result[Path]:
        b.log(f"  {fx.last_line(P.logs / 'match_gpu.log')}")
        return fx.run([cfg.colmap, "matches_importer", "--database_path", db, "--match_list_path", pairs,
                       "--match_type", "pairs", "--SiftMatching.use_gpu", "0",
                       "--TwoViewGeometry.max_num_trials", "3000"], P.logs / "colmap_verify.log", "match", env=COLMAP_ENV)
    return fmap(bind(bind(traverse(features, walk_keys(b)), match_all), verify), lambda _: b)


match = memoised("match", lambda b: (b.cfg.threads, "one camera per visit") if b.manifest.poses == "da3" else
                 ("sfm", b.cfg.sift_peak, b.cfg.sift_features),
                 lambda b: _match_sfm(b) if b.manifest.poses == "sfm" else _match(b))


# ---------- 4. accurate model, part 1: refine the shared poses with bundle adjustment ---------------------------
def _start_model(b: Build) -> Result[Path]:
    """Write DA3's poses as a COLMAP text model whose ids match the database, one lens (camera) per walk, each
    starting from the walk's known focal length, or from DA3's estimate for that walk's frames."""
    P = paths(b)
    db, m0 = P.colmap / "database.db", P.colmap / "m0"
    rows = fx.db_images(db)
    names = frame_names(b)
    key_of = {f.name: walk_key(f) for f in b.frames}
    known = {f"{c.id}/{w.id}" if w.id else c.id: w.focal for c in b.manifest.captures for w in c.walks}
    if [r[1] for r in rows] != names:
        return Err("refine", "COLMAP database images do not match the keyframes")
    visits_of: dict[int, set[str]] = {}
    for _, name, cam in rows:
        visits_of.setdefault(cam, set()).add(key_of[name])
    if any(len(v) != 1 for v in visits_of.values()) or len(visits_of) != len(known):
        return Err("refine", f"expected one COLMAP camera per walk, got {visits_of}")
    K = np.loadtxt(P.da3s / "intrinsic.txt").reshape(-1, 4)
    ph, pw = np.load(P.da3s / "results_output" / "frame_0.npz")["image"].shape[:2]

    def start_camera(cam: int, visit: str) -> Camera:
        idx = [i for i, n in enumerate(names) if key_of[n] == visit]
        W, H = Image.open(P.frames / names[idx[0]]).size
        f0 = known[visit] * max(W, H) if known[visit] else float(np.mean([K[idx, 0] * W / pw, K[idx, 1] * H / ph]))
        fx.db_set_simple_radial(db, cam, W, H, f0)
        b.log(f"  {visit}: start lens from {'manifest' if known[visit] else 'DA3'} f = {f0:.0f} px at {W}x{H}")
        return Camera(cam, "SIMPLE_RADIAL", W, H, (f0, W / 2, H / 2, 0.0))

    cams = [start_camera(cam, next(iter(v))) for cam, v in sorted(visits_of.items())]
    fx.write_atomic(m0 / "cameras.txt", write_cameras(cams))
    fx.write_atomic(m0 / "images.txt", write_images(rows, dict(zip(names, da3_poses(b)))))
    fx.write_atomic(m0 / "points3D.txt", "")
    return Ok(m0)


def visit_cameras(b: Build) -> dict[str, Camera]:
    """walk key -> its refined COLMAP camera (empty until the accurate model exists)."""
    d = paths(b).colmap / "final_txt"
    if not (d / "cameras.txt").exists():
        return {}
    cams = parse_cameras((d / "cameras.txt").read_text())
    key_of = {f.name: walk_key(f) for f in b.frames}
    return {key_of[n]: cams[c] for n, c in parse_image_cameras((d / "images.txt").read_text()).items() if n in key_of}


def _refine(b: Build) -> Result[Build]:
    cfg, P = b.cfg, paths(b)
    db = P.colmap / "database.db"
    for d in ["final", "final_txt"] + [f"tri{i}" for i in range(1, 10)] + [f"ba{i}" for i in range(1, 10)]:
        shutil.rmtree(P.colmap / d, ignore_errors=True)

    def round_(prev: Path, i: int) -> Result[Path]:
        tri, ba = P.colmap / f"tri{i}", P.colmap / f"ba{i}"
        tri.mkdir(parents=True)
        ba.mkdir(parents=True)
        return bind(fx.run([cfg.colmap, "point_triangulator", "--database_path", db, "--image_path", P.frames,
                            "--input_path", prev, "--output_path", tri], P.logs / f"colmap_tri{i}.log", "refine",
                           env=COLMAP_ENV),
                    lambda _: fmap(fx.run([cfg.colmap, "bundle_adjuster", "--input_path", tri, "--output_path", ba,
                                           "--BundleAdjustment.refine_focal_length", "1",
                                           "--BundleAdjustment.refine_extra_params", "1"],
                                          P.logs / f"colmap_ba{i}.log", "refine", env=COLMAP_ENV), lambda _: ba))

    def rounds(m0: Path) -> Result[Path]:
        acc: Result[Path] = Ok(m0)
        for i in range(1, cfg.ba_rounds + 1):
            acc = bind(acc, lambda prev, i=i: round_(prev, i))
        return acc

    def convert(last: Path) -> Result[Build]:
        out = Ok(last)
        for kind, d in (("BIN", "final"), ("TXT", "final_txt")):
            (P.colmap / d).mkdir()
            out = bind(out, lambda _, kind=kind, d=d: fx.run(
                [cfg.colmap, "model_converter", "--input_path", last, "--output_path", P.colmap / d,
                 "--output_type", kind], P.logs / f"colmap_convert_{d}.log", "refine", env=COLMAP_ENV))

        def report(_: Path) -> Build:
            n = len(refined_poses(b) or {})
            lenses = ", ".join(f"{v} f={c.params[0]:.0f}px" for v, c in sorted(visit_cameras(b).items()))
            b.log(f"  refined {n}/{len(b.frames)} cameras; lenses: {lenses}")
            if n != len(b.frames):
                raise RuntimeError(f"bundle adjustment kept only {n} of {len(b.frames)} cameras")
            return b
        return bind(out, attempt("refine", report))

    return bind(bind(_start_model(b), rounds), convert)


def sfm_points(b: Build) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """capture id -> (xyz in viewer space, rgb) of the 3D points its frames see: this place's quick preview."""
    P, M = paths(b), viewer_M(b)
    d = P.colmap / "final_txt"
    cap_of = {f.name: f.capture for f in b.frames}
    cap = {i: cap_of[n] for i, n in parse_image_ids((d / "images.txt").read_text()).items()}
    pts = parse_points((d / "points3D.txt").read_text())
    xyz, rgb = np.array([p[0] for p in pts]), np.array([p[1] for p in pts], np.uint8)
    seen = [{cap[i] for i in p[2]} for p in pts]

    def of(cid: str) -> tuple[np.ndarray, np.ndarray]:
        m = np.array([cid in s for s in seen])
        return (xyz[m] @ M[:3, :3].T + M[:3, 3]).astype(np.float32), rgb[m]
    return {c.id: of(c.id) for c in b.manifest.captures}


def sfm_overview(b: Build, poses: dict[str, np.ndarray], room: float) -> str | None:
    """The first visit's frame that looks across the room best (only frames that become scene cameras count)."""
    d = paths(b).colmap / "final_txt"
    first = b.manifest.captures[0].id
    names = [f.name for f in b.frames if f.capture == first and f.name in poses][::2]
    at = {n: k for k, n in enumerate(names)}
    ids = {i: at[n] for i, n in parse_image_ids((d / "images.txt").read_text()).items() if n in at}
    pts = parse_points((d / "points3D.txt").read_text())
    hits = np.array([(k, ids[i]) for k, p in enumerate(pts) for i in p[2] if i in ids], np.int64).reshape(-1, 2)
    M = viewer_M(b)
    xyz = np.array([p[0] for p in pts]) @ M[:3, :3].T + M[:3, 3]
    return overview_frame(names, poses, xyz, hits[:, 0], hits[:, 1], room)


def publish_sfm(b: Build, model: Path) -> Result[Build]:
    """Make a COLMAP reconstruction this place's refined model: final/, final_txt/, viewer frame and preview points."""
    cfg, P = b.cfg, paths(b)

    def convert(_: object) -> Result[Path]:
        out: Result[Path] = Ok(model)
        for kind, d in (("BIN", "final"), ("TXT", "final_txt")):
            shutil.rmtree(P.colmap / d, ignore_errors=True)
            (P.colmap / d).mkdir(parents=True)
            out = bind(out, lambda _, kind=kind, d=d: fx.run(
                [cfg.colmap, "model_converter", "--input_path", model, "--output_path", P.colmap / d,
                 "--output_type", kind], P.logs / f"colmap_convert_{d}.log", "refine", env=COLMAP_ENV))
        return out

    def report(_: Path) -> Build:
        T = refined_poses(b) or {}
        fx.write_atomic(P.root / "viewer_frame.json", json.dumps(viewer_frame(np.stack(list(T.values()))).tolist()))
        for cid, (xyz, rgb) in sfm_points(b).items():
            fx.write_atomic(P.data / "points" / f"{cid}.bin", encode_points(xyz, rgb))
        lenses = visit_cameras(b)
        for key in walk_keys(b):
            mine = [f.name for f in b.frames if walk_key(f) == key]
            lens = f", lens f={lenses[key].params[0]:.0f}px" if key in lenses else ""
            b.log(f"  {key}: {sum(n in T for n in mine)} of {len(mine)} frames placed{lens}")
        lost = [c.id for c in b.manifest.captures
                if 2 * sum(f.name in T for f in b.frames if f.capture == c.id) < sum(f.capture == c.id for f in b.frames)]
        if lost:
            raise RuntimeError(f"less than half of the frames of {', '.join(lost)} could be placed")
        return b
    return bind(convert(None), attempt("refine", report))


def _refine_sfm(b: Build) -> Result[Build]:
    """poses "sfm": incremental reconstruction from the verified matches; the largest model becomes the scene."""
    cfg, P = b.cfg, paths(b)
    out = P.colmap / "sfm"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    ran = fx.run([cfg.colmap, "mapper", "--database_path", P.colmap / "database.db", "--image_path", P.frames,
                  "--output_path", out, "--Mapper.num_threads", "16", "--Mapper.ba_global_images_ratio", "1.2",
                  "--Mapper.ba_global_points_ratio", "1.2"], P.logs / "colmap_mapper.log", "refine", env=COLMAP_ENV)

    def biggest(_: object) -> Path:
        return max((d for d in out.iterdir() if d.is_dir()), key=lambda d: (d / "images.bin").stat().st_size)
    return bind(bind(ran, attempt("refine", biggest)), lambda m: publish_sfm(b, m))


refine = memoised("refine", lambda b: (b.cfg.ba_rounds, "one camera per visit") if b.manifest.poses == "da3" else "sfm",
                  lambda b: _refine_sfm(b) if b.manifest.poses == "sfm" else _refine(b))


# ---------- 5. one scene per date (same refined space, only that date's images) --------------------------------
def _split_one(b: Build, cap: Capture) -> Result[Path]:
    cfg, P = b.cfg, paths(b)
    d = P.dates / cap.id
    shutil.rmtree(d, ignore_errors=True)
    placed = refined_poses(b) or {}                 # "sfm" may leave a few frames out: no pose, nothing to train on
    mine = [f.name for f in b.frames if f.capture == cap.id and f.name in placed]
    others = [f.name for f in b.frames if f.capture != cap.id and f.name in placed]
    fx.link_tree(mine, P.frames, d / "images")
    if cfg.data_factor > 1:                     # gsplat wants images_<f>; it makes its own resized PNGs from it
        (d / f"images_{cfg.data_factor}").symlink_to("images")
    fx.write_atomic(d / "delete.txt", "".join(n + "\n" for n in others))
    (d / "sparse" / "0").mkdir(parents=True)
    return fx.run([cfg.colmap, "image_deleter", "--input_path", P.colmap / "final", "--output_path", d / "sparse" / "0",
                   "--image_names_path", d / "delete.txt"], P.logs / f"split_{cap.id}.log", "split", env=COLMAP_ENV)


split = memoised("split", lambda b: b.cfg.data_factor,
                 lambda b: fmap(traverse(lambda c: _split_one(b, c), b.manifest.captures), lambda _: b))


# ---------- 6. accurate model, part 2: one Gaussian splat per date ----------------------------------------------
def train_steps(b: Build) -> int:
    return b.manifest.splat_steps or b.cfg.splat_steps


def quality(b: Build, cap: Capture) -> dict:
    s = fx.read_json(paths(b).results / cap.id / "stats" / f"val_step{train_steps(b) - 1}.json", {})
    return {k: round(float(s[k]), 4) for k in ("psnr", "ssim", "lpips", "num_GS") if k in s}


def _train_one(b: Build, cap: Capture) -> Result[dict]:
    cfg, P = b.cfg, paths(b)
    out = P.results / cap.id
    fp = fingerprint(b.fp, cap.id)
    done = P.stamps / f"train_{cap.id}.json"
    ckpt = out / "ckpts" / f"ckpt_{train_steps(b) - 1}_rank0.pt"
    if (fx.read_json(done) or {}).get("fp") == fp and ckpt.exists():
        b.log(f"  {cap.id}: cached {quality(b, cap)}")
        return Ok(quality(b, cap))
    shutil.rmtree(out, ignore_errors=True)
    t0 = time.time()
    steps = str(train_steps(b))
    ran = fx.run([cfg.gsplat_python, "examples/simple_trainer.py", "default", "--data_dir", P.dates / cap.id,
                  "--data_factor", str(cfg.data_factor), "--result_dir", out, "--max_steps", steps,
                  "--eval_steps", steps, "--save_steps", steps, "--disable_viewer"]
                 + (["--pose_opt"] if cfg.pose_opt else []),
                 P.logs / f"train_{cap.id}.log", "train", cwd=cfg.gsplat_dir,
                 env={"CUDA_HOME": str(cfg.cuda_home), "PATH": f"{cfg.cuda_home}/bin:{os.environ.get('PATH', '')}"})

    def after(_: Path) -> dict:
        q = quality(b, cap)
        if not ckpt.exists():
            raise RuntimeError(f"no checkpoint at {ckpt}")
        fx.write_atomic(done, json.dumps({"fp": fp, "time": time.time()}))
        b.log(f"  {cap.id}: {time.time() - t0:.0f} s, PSNR {q.get('psnr')}, SSIM {q.get('ssim')}, "
              f"{q.get('num_GS', 0):,.0f} splats")
        return q
    return bind(ran, attempt("train", after))


def _train(b: Build) -> Result[Build]:
    return fmap(traverse(lambda c: _train_one(b, c), b.manifest.captures), lambda _: b)


def train(b: Build) -> Result[Build]:
    return _train(replace(b, fp=fingerprint(b.fp, "train", train_steps(b), b.cfg.data_factor, b.cfg.pose_opt)))


# ---------- 7. export for the viewer (+ Prolog facts) ----------------------------------------------------------
def _export_splat(b: Build, cap: Capture) -> Result[dict]:
    cfg, P = b.cfg, paths(b)
    ckpt = P.results / cap.id / "ckpts" / f"ckpt_{train_steps(b) - 1}_rank0.pt"
    out = P.data / "splats" / f"{cap.id}.splat"
    if not ckpt.exists():
        return Ok({})
    refined = refined_poses(b) or {}
    room = room_scale(apply(viewer_M(b), np.stack(list(refined.values())))) if refined else 1.0
    ran = fx.run([cfg.gsplat_python, PROJECT / "memories" / "tools" / "export_splat.py", P.dates / cap.id, ckpt,
                  P.root / "viewer_frame.json", out, str(cfg.data_factor), f"{room:.6f}"],
                 P.logs / f"export_{cap.id}.log", "export", cwd=cfg.gsplat_dir)
    return fmap(ran, lambda _: {"splat": f"splats/{cap.id}.splat", **(fx.read_json(Path(str(out) + ".json"), {}))})


def _cut_clip(b: Build, clip: Clip) -> Result[dict]:
    """Re-encode a clip for the browser (and strip metadata such as GPS) - a segment of a walk-through, or a whole
    separately filmed video."""
    cfg, P = b.cfg, paths(b)
    cap = b.manifest.capture(clip.capture)
    src = clip.video or (cap.walk(clip.walk).video if clip.walk else cap.video)
    out = P.data / "clips" / f"{clip.id}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    span = ["-ss", str(clip.start)] + (["-to", str(clip.end)] if clip.end is not None else [])

    def cut(stream: dict) -> Result[dict]:
        w, h = display_size(stream, cfg.clip_height)
        return fmap(fx.run([cfg.ffmpeg, "-y", "-v", "error", *span, "-i", src, "-map_metadata", "-1",
                            "-vf", f"scale={w}:{h}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", out],
                           P.logs / f"clip_{clip.id}.log", "export"),
                    lambda _: {"video": f"clips/{clip.id}.mp4", "video_aspect": round(w / h, 5)})
    return bind(fx.probe(cfg.ffprobe, src), cut)


# ---------- 7. place separately filmed clips in the shared space ----------------------------------------------------
# A few frames of each clip are matched against the room's keyframes and registered into the refined COLMAP model
# (on a copy of the database, so the cached stages stay valid). The clip is anchored where its camera was.
ANCHOR_AT = (0.25, 0.5, 0.75)          # fractions of the clip's length


def _anchor_frames(b: Build, clip: Clip, out_dir: Path) -> Result[tuple[str, ...]]:
    cfg, P = b.cfg, paths(b)

    def grab(stream: dict) -> Result[tuple[str, ...]]:
        W, H = display_size(stream, cfg.frame_long_side)
        start = clip.start
        end = clip.end if clip.end is not None else float(stream.get("duration") or start + 1)

        def one(kf: tuple[int, float]) -> Result[str]:
            k, frac = kf
            name = f"{clip.id}_{k}.jpg"
            return fmap(fx.run([cfg.ffmpeg, "-y", "-v", "error", "-ss", f"{start + frac * (end - start):.3f}",
                                "-i", clip.video, "-frames:v", "1", "-vf", f"scale={W}:{H}", "-q:v", "2",
                                out_dir / name], P.logs / f"anchor_{clip.id}_{k}.log", "anchor"), lambda _: name)
        return traverse(one, enumerate(ANCHOR_AT))
    return bind(fx.probe(cfg.ffprobe, clip.video), grab)


def _anchor(b: Build) -> Result[Build]:
    cfg, P = b.cfg, paths(b)
    A = P.colmap / "anchor"
    shutil.rmtree(A, ignore_errors=True)
    ext = [c for c in b.manifest.clips if c.video]
    if not ext:
        return Ok(b)
    (A / "images").mkdir(parents=True)
    db = A / "anchor.db"
    shutil.copy(P.colmap / "database.db", db)
    colmap = lambda args, log: fx.run([cfg.colmap, *args], P.logs / f"anchor_{log}.log", "anchor", env=COLMAP_ENV)

    def features(clip: Clip) -> Result[tuple[str, ...]]:
        def extract(names: tuple[str, ...]) -> Result[tuple[str, ...]]:
            lst = fx.write_atomic(A / f"{clip.id}.txt", "".join(n + "\n" for n in names))
            return fmap(colmap(["feature_extractor", "--database_path", db, "--image_path", A / "images",
                                "--image_list_path", lst, "--ImageReader.single_camera", "1",
                                "--ImageReader.camera_model", "SIMPLE_RADIAL", "--SiftExtraction.use_gpu", "0",
                                "--SiftExtraction.num_threads", str(cfg.threads)], f"features_{clip.id}"),
                        lambda _: names)
        return bind(_anchor_frames(b, clip, A / "images"), extract)

    def match(per_clip: tuple) -> Result[Path]:
        placed = refined_poses(b) or {}
        keyframes = [n for n in frame_names(b) if n in placed][::2]
        pairs = fx.write_atomic(A / "pairs.txt", "".join(f"{n} {k}\n" for ns in per_clip for n in ns for k in keyframes))
        return colmap(["matches_importer", "--database_path", db, "--match_list_path", pairs, "--match_type", "pairs",
                       "--SiftMatching.use_gpu", "0", "--SiftMatching.num_threads", str(cfg.threads)], "matching")

    def register(_: Path) -> Result[Path]:
        (A / "model").mkdir()
        (A / "txt").mkdir()
        return bind(colmap(["image_registrator", "--database_path", db, "--input_path", P.colmap / "final",
                            "--output_path", A / "model"], "register"),
                    lambda _: colmap(["model_converter", "--input_path", A / "model", "--output_path", A / "txt",
                                      "--output_type", "TXT"], "convert"))

    def read(_: Path) -> Build:
        text = (A / "txt" / "images.txt").read_text()
        poses, cams = parse_images(text), parse_cameras((A / "txt" / "cameras.txt").read_text())
        cam_of = parse_image_cameras(text)
        placed = {}
        for clip in ext:
            got = [k for k in range(len(ANCHOR_AT)) if f"{clip.id}_{k}.jpg" in poses]
            if not got:
                b.log(f"  {clip.id}: NOT placed - its frames do not overlap enough with the room's keyframes")
                continue
            name = f"{clip.id}_{min(got, key=lambda k: abs(ANCHOR_AT[k] - 0.5))}.jpg"   # prefer the middle frame
            cam = cams[cam_of[name]]
            placed[clip.id] = {"c2w": poses[name].tolist(), "fov_y": fov_y_deg(cam.params[0], cam.height),
                               "aspect": cam.width / cam.height, "frames_placed": len(got)}
            b.log(f"  {clip.id}: placed ({len(got)}/{len(ANCHOR_AT)} frames registered, lens f={cam.params[0]:.0f}px)")
        fx.write_atomic(A / "clip_poses.json", json.dumps(placed))
        return b

    return bind(bind(bind(traverse(features, ext), match), register), attempt("anchor", read))


def _file_id(p: str) -> tuple | None:
    return (Path(p).stat().st_size, int(Path(p).stat().st_mtime)) if Path(p).exists() else None


anchor = memoised("anchor", lambda b: [(c.id, c.video, c.start, c.end, _file_id(c.video))
                                       for c in b.manifest.clips if c.video], _anchor)


def visit_fovs(b: Build, refined: bool) -> dict[str, tuple[float, float]]:
    """walk key -> (vertical field of view in degrees, aspect) from that walk's lens."""
    vc = visit_cameras(b) if refined else {}
    names = frame_names(b)
    key_of = {f.name: walk_key(f) for f in b.frames}

    def one(key: str) -> tuple[float, float]:
        if key in vc:
            c = vc[key]
            return fov_y_deg(c.params[0], c.height), c.width / c.height
        if b.manifest.poses == "sfm":                  # none of this walk's frames could be placed: assume a 1x phone
            return 60.0, 9 / 16
        K = np.loadtxt(paths(b).da3s / "intrinsic.txt").reshape(-1, 4)
        ph, pw = np.load(paths(b).da3s / "results_output" / "frame_0.npz")["image"].shape[:2]
        idx = [i for i, n in enumerate(names) if key_of[n] == key]
        return fov_y_deg(float(K[idx, 1].mean()), ph), pw / ph
    return {k: one(k) for k in walk_keys(b)}


def write_scene(b: Build, files: dict, clip_files: dict) -> Path:
    """Shared by the fast and the accurate stages: the viewer always gets the best poses that exist so far."""
    P, M = paths(b), viewer_M(b)
    refined = refined_poses(b)
    raw = refined if refined else dict(zip(frame_names(b), da3_poses(b)))
    names = sorted(raw)
    T = apply(M, np.stack([raw[n] for n in names]))
    anchors = {k: {**v, "c2w": apply(M, np.array(v["c2w"])[None])[0]}
               for k, v in (fx.read_json(P.colmap / "anchor" / "clip_poses.json", {}) if refined else {}).items()}
    poses = dict(zip(names, T))
    scene = scene_dict(b.manifest, b.frames, poses, room_scale(T), visit_fovs(b, bool(refined)),
                       files, clip_files, anchors)
    scene["poses"] = ("sfm (COLMAP from image matches)" if b.manifest.poses == "sfm" else
                      "refined (COLMAP bundle adjustment)" if refined else "fast (DA3-Streaming)")
    thumb = thumb_frame(b.manifest, b.frames, poses, room_scale(T))
    if b.manifest.poses == "sfm" and refined:
        thumb = sfm_overview(b, poses, room_scale(T)) or thumb
        mine = [f.name for f in b.frames if f.capture == b.manifest.captures[0].id and f.name in poses][::2]
        scene["dates"][0]["start_cam"] = mine.index(thumb)      # the viewer opens on the same frame
    if thumb and (P.frames / thumb).exists():          # the start-screen picture: what the viewer opens on
        with Image.open(P.frames / thumb) as im:
            im.convert("RGB").resize((640, round(640 * im.height / im.width))).save(P.data / "thumb.jpg", quality=82)
        scene["thumb"] = "thumb.jpg"
    return fx.write_atomic(P.data / "scene.json", json.dumps(scene, indent=1))


def point_files(b: Build) -> dict:
    P = paths(b)
    return {c.id: {"points": f"points/{c.id}.bin",
                   "n_points": (P.data / "points" / f"{c.id}.bin").stat().st_size // 15}
            for c in b.manifest.captures if (P.data / "points" / f"{c.id}.bin").exists()}


def export(b: Build) -> Result[Build]:
    P = paths(b)
    fx.write_atomic(P.data / "facts.pl", facts_for(b.manifest))
    splats = traverse(lambda c: fmap(_export_splat(b, c), lambda d: (c.id, d)), b.manifest.captures)
    clips = traverse(lambda c: fmap(_cut_clip(b, c), lambda d: (c.id, d)), b.manifest.clips)

    def write(s: tuple, c: tuple) -> Build:
        pts = point_files(b)
        files = {cid: {**pts.get(cid, {}), **d, "quality": quality(b, b.manifest.capture(cid))} for cid, d in s}
        write_scene(b, files, dict(c))
        b.log(f"  wrote {P.data / 'scene.json'}: {sum('splat' in d for d in files.values())} splat dates, "
              f"{len(c)} clips")
        return b
    return bind(splats, lambda s: bind(clips, attempt("export", lambda c: write(s, c))))


def preview(b: Build) -> Result[Build]:
    """Quick scene.json right after the fast model, so the viewer can show point clouds while splats train."""
    if b.manifest.poses == "sfm" and not refined_poses(b):
        return Ok(b)
    def go(b: Build) -> Build:
        fx.write_atomic(paths(b).data / "facts.pl", facts_for(b.manifest))      # search works from here on
        write_scene(b, point_files(b), {})
        return b
    return attempt("preview", go)(b)
