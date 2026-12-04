"""Property and unit tests for the pure functional core (no GPU, no videos needed)."""
from __future__ import annotations

import json

from datetime import datetime
from pathlib import Path

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from memories.fp import Err, Ok, attempt, bind, compose, pipe, run_steps, sequence, traverse
from memories.frames import display_size, frame_name, frame_refs, pick_sharpest, sharpness, window_of
from memories.geometry import (apply, choose_pairs, quat_mul, quat_to_rot, rot_to_quat, rotation_between,
                               up_vector, viewer_frame)
from memories.model import parse_manifest, stamp
from memories.splat import (SPLAT_DTYPE, Splats, choose_rules, clean, decode, encode, floater_mask, prune, sigmoid,
                            transform)
from memories.stages import same_frame_size

scores = st.lists(st.floats(0, 1e6, allow_nan=False), min_size=0, max_size=300)
fps = st.sampled_from([24.0, 30.0, 59.94, 60.0])
targets = st.sampled_from([1.0, 2.0, 5.0, 10.0])


# ---------- fp ----------------------------------------------------------------------------------------------------
def test_pipe_and_compose():
    inc, dbl = (lambda x: x + 1), (lambda x: x * 2)
    assert pipe(3, inc, dbl) == 8 == compose(inc, dbl)(3)


@given(st.integers())
def test_result_monad_laws(x):
    f = lambda v: Ok(v + 1)
    g = lambda v: Ok(v * 2)
    assert bind(Ok(x), f) == f(x)                                         # left identity
    assert bind(Ok(x), Ok) == Ok(x)                                       # right identity
    assert bind(bind(Ok(x), f), g) == bind(Ok(x), lambda v: bind(f(v), g))  # associativity


def test_errors_are_values_and_stop_the_chain():
    boom = attempt("divide", lambda x: 1 / x)
    assert isinstance(boom(0), Err) and boom(0).stage == "divide"
    ran = []
    out = traverse(lambda x: (ran.append(x), Ok(x) if x < 2 else Err("s", "too big"))[1], [0, 1, 2, 3])
    assert isinstance(out, Err) and ran == [0, 1, 2]                   # 3 never ran
    assert sequence([Ok(1), Ok(2)]) == Ok((1, 2))
    logs = []
    assert run_steps([("a", lambda v: Ok(v + 1)), ("b", lambda v: Err("b", "no")), ("c", lambda v: Ok(0))], 1,
                     logs.append) == Err("b", "no")
    assert not any("[c]" in l for l in logs)


# ---------- keyframes -----------------------------------------------------------------------------------------------
@given(scores, fps, targets)
def test_keyframes_are_an_ordered_subset_with_one_per_window(s, src, tgt):
    picked = list(pick_sharpest(enumerate(s), src, tgt))
    assert picked == sorted(set(picked))                                  # ordered, no duplicates
    assert all(0 <= i < len(s) for i in picked)                           # subset of the input
    windows = [window_of(i, src, tgt) for i in picked]
    assert len(windows) == len(set(windows))                              # at most one per window
    assert set(windows) == {window_of(i, src, tgt) for i in range(len(s))}  # every window represented


@given(scores, fps, targets)
def test_keyframe_is_the_sharpest_in_its_window(s, src, tgt):
    for i in pick_sharpest(enumerate(s), src, tgt):
        w = window_of(i, src, tgt)
        assert s[i] == max(s[j] for j in range(len(s)) if window_of(j, src, tgt) == w)


def test_keyframes_are_lazy():
    def endless():
        i = 0
        while True:
            yield i, float(i % 7)
            i += 1
    gen = pick_sharpest(endless(), 30, 5)
    assert [next(gen) for _ in range(3)] == [5, 6, 13]


def test_sharpness_prefers_edges():
    flat = np.full((32, 32), 128, np.uint8)
    checker = (np.indices((32, 32)).sum(0) % 2 * 255).astype(np.uint8)
    assert sharpness(checker) > sharpness(flat) == 0


def test_frame_names_sort_by_date_then_time():
    names = [frame_name(1, 3), frame_name(0, 120), frame_name(1, 0), frame_name(0, 2)]
    assert sorted(names) == [frame_name(0, 2), frame_name(0, 120), frame_name(1, 0), frame_name(1, 3)]
    refs = frame_refs(2, "v3", [0, 30], 30.0)
    assert refs[1].time == 1.0 and refs[1].capture == "v3"


def test_display_size_handles_phone_rotation():
    stream = {"width": 3840, "height": 2160, "side_data_list": [{"rotation": -90}]}
    assert display_size(stream, 1920) == (1080, 1920)
    assert display_size({"width": 1920, "height": 1080}, 4000) == (1920, 1080)


# ---------- geometry ------------------------------------------------------------------------------------------------
unit = st.lists(st.floats(-1, 1, allow_nan=False), min_size=4, max_size=4).filter(lambda q: np.linalg.norm(q) > 0.1)


@given(unit)
def test_quaternion_round_trip(q):
    R = quat_to_rot(q)
    assert np.allclose(quat_to_rot(rot_to_quat(R)), R, atol=1e-9)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)


@given(unit, unit)
def test_quaternion_product_matches_matrix_product(a, b):
    a, b = np.array(a) / np.linalg.norm(a), np.array(b) / np.linalg.norm(b)
    assert np.allclose(quat_to_rot(quat_mul(a, b)), quat_to_rot(a) @ quat_to_rot(b), atol=1e-9)


def random_cameras(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.tile(np.eye(4), (n, 1, 1))
    for i in range(n):
        q = rng.normal(size=4)
        out[i, :3, :3] = quat_to_rot(q)
        out[i, :3, 3] = rng.normal(size=3)
    return out


def test_rotation_between_and_viewer_frame_make_up_point_up():
    for a in ([0, 0, 1.0], [0, -1.0, 0], [0.3, 0.4, -0.5]):
        R = rotation_between(np.array(a), np.array([0, 1.0, 0]))
        assert np.allclose(R @ (np.array(a) / np.linalg.norm(a)), [0, 1, 0], atol=1e-9)
    tilt = quat_to_rot([0.9, 0.3, 0.1, 0.2])                              # cameras held upright in a tilted world
    cams = np.tile(np.eye(4), (5, 1, 1))
    cams[:, :3, :3] = tilt
    cams[:, :3, 3] = np.arange(15).reshape(5, 3)
    M = viewer_frame(cams)
    assert np.allclose(up_vector(apply(M, cams)), [0, 1, 0], atol=1e-9)
    assert np.allclose(apply(M, cams)[:, :3, 3].mean(0), 0, atol=1e-9)


def test_pairs_are_unique_ordered_and_tie_dates_together():
    cams = random_cameras(40)
    groups = ["a"] * 20 + ["b"] * 20
    pairs = choose_pairs(cams, groups)
    assert len(pairs) == len(set(pairs)) and all(i < j for i, j in pairs)
    assert all((i, i + 1) in pairs for i in range(19))                   # time neighbours always matched
    assert any(groups[i] != groups[j] for i, j in pairs)                 # some pairs cross dates


# ---------- splats --------------------------------------------------------------------------------------------------
def random_splats(n: int = 50, seed: int = 1) -> Splats:
    rng = np.random.default_rng(seed)
    return Splats(rng.normal(size=(n, 3)), rng.normal(size=(n, 4)), rng.normal(-3, 1, size=(n, 3)),
                  rng.normal(size=n), rng.normal(size=(n, 3)))


def similarity(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    M = np.eye(4)
    M[:3, :3] = rng.uniform(0.5, 2) * quat_to_rot(rng.normal(size=4))
    M[:3, 3] = rng.normal(size=3)
    return M


def test_transform_composes_and_inverts():
    s, A, B = random_splats(), similarity(2), similarity(3)
    ab = transform(B, transform(A, s))
    direct = transform(B @ A, s)
    assert np.allclose(ab.means, direct.means) and np.allclose(ab.log_scales, direct.log_scales)
    assert np.allclose(np.abs((ab.quats * direct.quats).sum(1)), 1)      # same rotation (q and -q are equal)
    back = transform(np.linalg.inv(A), transform(A, s))
    assert np.allclose(back.means, s.means) and np.allclose(back.log_scales, s.log_scales)


def test_transform_rotates_each_splat_covariance_correctly():
    s, M = random_splats(5), similarity(4)
    t = transform(M, s)
    k = np.cbrt(np.linalg.det(M[:3, :3]))
    for i in range(5):
        cov = lambda R, ls: R @ np.diag(np.exp(2 * ls)) @ R.T
        expect = M[:3, :3] @ cov(quat_to_rot(s.quats[i]), s.log_scales[i]) @ M[:3, :3].T
        assert np.allclose(cov(quat_to_rot(t.quats[i]), t.log_scales[i]), expect)
        assert k > 0


def test_floater_mask_drops_haze_needles_and_strays_only():
    pos = np.array([[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0], [10.0, 0, 0], [0.3, 0, 0]])
    scales = np.array([[0.01, 0.01, 0.01],      # normal
                       [0.01, 0.01, 0.01],      # haze (alpha below)
                       [0.001, 0.002, 0.1],     # needle: 50x longer than wide, 10% of the room
                       [0.01, 0.01, 0.01],      # stray: 10 rooms from the only camera
                       [0.001, 0.002, 0.005]])  # thin but short: a real fine detail, kept
    alpha = np.array([0.9, 0.01, 0.9, 0.9, 0.9])
    keep_, st = floater_mask(pos, scales, alpha, np.zeros((1, 3)), room=1.0)
    assert keep_.tolist() == [True, False, False, False, True]
    assert st == {"haze": 1, "needles": 1, "strays": 1, "kept": 2}
    s = Splats(pos, np.tile([1.0, 0, 0, 0], (5, 1)), np.log(scales), np.log(alpha / (1 - alpha)), np.zeros((5, 3)))
    cleaned, _ = clean(s, np.zeros((1, 3)), 1.0)
    assert len(cleaned.means) == 2


def test_a_visit_can_have_several_walks_and_one_video_stays_as_before(tmp_path):
    base = {"place": "lounge", "captures": [
        {"id": "v1", "when": "2026-11-18T17:08", "video": "a.mp4"},
        {"id": "v4", "when": "2026-11-24T12:48", "videos": [{"id": "main", "video": "m.mp4", "focal": 0.877},
                                                             {"id": "wide", "video": "w.mp4"}]}],
        "clips": [{"id": "k", "capture": "v4", "walk": "wide", "start": 1, "end": 2, "title": "t"}]}
    m = parse_manifest(base, tmp_path).value
    v1, v4 = m.captures
    assert [w.id for w in v1.walks] == [""] and v1.video.endswith("a.mp4")
    assert [(w.id, w.focal) for w in v4.walks] == [("main", 0.877), ("wide", None)]
    assert v4.walk(m.clips[0].walk).video.endswith("w.mp4")
    default = json.loads(json.dumps(base)); del default["clips"][0]["walk"]
    assert parse_manifest(default, tmp_path).value.clips[0].walk == "main"      # the first walk
    bad = json.loads(json.dumps(base)); bad["clips"][0]["walk"] = "nope"
    assert isinstance(parse_manifest(bad, tmp_path), Err)
    same = json.loads(json.dumps(base)); same["captures"][1]["videos"][1]["id"] = "main"
    assert isinstance(parse_manifest(same, tmp_path), Err)
    assert frame_name(0, 17) == "d00_00017.jpg" and frame_name(3, 17, 1) == "d03b_00017.jpg"
    assert frame_refs(3, "v4", [5], 10.0, 1, "wide")[0].walk == "wide"


def test_partner_pairs_tie_every_walk_to_every_other_and_skip_known_ones():
    from memories.geometry import partner_pairs
    walks = ["a"] * 4 + ["b"] * 3
    score = np.zeros((7, 7), int)
    score[0, 3] = score[3, 0] = 90                     # a loop closure inside walk a
    score[1, 5] = score[5, 1] = 80                     # the true overlap between the walks
    pairs = partner_pairs(score, walks, same=1, other=1, seq=1)
    assert (0, 3) in pairs and (1, 5) in pairs and {(0, 1), (1, 2), (2, 3), (4, 5), (5, 6)} <= set(pairs)
    assert all(i < j for i, j in pairs)
    assert all(any(walks[i] != walks[j] and k in (i, j) for i, j in pairs) for k in range(7))   # everyone is tied
    assert (1, 5) not in partner_pairs(score, walks, 1, 1, 1, skip={(1, 5)})


def test_match_based_places_and_reading_colmap_points(tmp_path):
    from memories.colmap_io import parse_image_ids, parse_points
    base = {"place": "lounge", "captures": [{"id": "v1", "date": "2026-11-18", "video": "a.mp4"}]}
    assert parse_manifest(base, tmp_path).value.poses == "da3"
    m = parse_manifest({**base, "poses": "sfm", "splat_steps": 20000}, tmp_path).value
    assert m.poses == "sfm" and m.splat_steps == 20000
    assert isinstance(parse_manifest({**base, "poses": "guess"}, tmp_path), Err)
    images = """# header
7 1 0 0 0 0 0 0 1 d00_00001.jpg

9 1 0 0 0 0 0 0 2 d03b_00004.jpg
10 20 -1
"""
    assert parse_image_ids(images) == {7: "d00_00001.jpg", 9: "d03b_00004.jpg"}
    points = """# header
1 0.5 1 -2 255 0 9 0.7 7 12 9 3
2 0 0 0 1 2 3 0.1 9 4
"""
    (xyz, rgb, seen), (_, _, seen2) = parse_points(points)
    assert xyz == (0.5, 1.0, -2.0) and rgb == (255, 0, 9) and seen == {7, 9} and seen2 == {9}


def test_overview_frame_prefers_looking_across_the_room_to_a_close_up():
    from memories.scene import overview_frame
    eye = np.eye(4)                                    # looks along +z, level
    poses = {"close": eye, "across": eye.copy()}
    rng = np.random.default_rng(0)
    near = np.c_[rng.uniform(-0.2, 0.2, (200, 2)), rng.uniform(0.15, 0.25, 200)]    # a wall right in front
    far = np.c_[rng.uniform(-1, 1, (150, 2)), rng.uniform(0.8, 2.0, 150)]           # the whole room
    xyz = np.r_[near, far]
    image = np.r_[np.zeros(200, int), np.ones(150, int)]
    assert overview_frame(["close", "across"], poses, xyz, np.arange(350), image, 1.0) == "across"
    assert overview_frame([], {}, xyz, np.arange(0), np.arange(0), 1.0) is None


def test_best_view_matches_the_viewer_rule():
    from memories.scene import best_view
    cams = np.array([[-0.2, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 1], [0.2, 0, 0, 0, 0, 1], [1, 0, 0, 1, 0, 0]], float)
    assert best_view(cams, 1.0) == 1                   # the middle frame sees where all three looked
    assert best_view(np.zeros((0, 6)), 1.0) == -1
    outlier = np.vstack([cams, [0, -3, -3, 0, 0.7, 0.7]])   # a mis-placed frame far away sees "everything"
    assert best_view(outlier, 1.0) == 1


def test_cleanup_keeps_only_rules_that_are_cheap_on_held_out_frames():
    rules = {"haze": np.array([True, False, False, False]),       # cheap: costs 0.1 dB
             "needles": np.array([False, True, False, False]),    # cheap: another 0.1 dB
             "strays": np.array([False, False, True, True])}      # deletes real walls: costs 15 dB
    cost = {0: 0.1, 1: 0.1, 2: 7.5, 3: 7.5}                       # what removing each splat costs

    def psnr(keep_mask):                                          # a fake renderer: 30 dB minus what is missing
        return 30.0 if keep_mask is None else 30.0 - sum(cost[i] for i in range(4) if not keep_mask[i])

    kept, rep = choose_rules(rules, psnr, budget_db=0.3)
    assert kept.tolist() == [False, False, True, True]
    assert [rep["rules"][k]["used"] for k in ("haze", "needles", "strays")] == [True, True, False]
    assert rep["psnr_before"] == 30.0 and rep["psnr_after"] == 29.8 and rep["kept"] == 2


def test_splat_encoding_is_32_bytes_each_and_keeps_positions():
    s = prune(random_splats(200), min_opacity=0.2)
    assert (sigmoid(s.opacity_logits) >= 0.2).all()
    buf = encode(s)
    assert SPLAT_DTYPE.itemsize == 32 and len(buf) == 32 * len(s.means)
    d = decode(buf)
    assert np.allclose(np.sort(d["pos"][:, 0]), np.sort(s.means[:, 0].astype(np.float32)))
    assert (np.linalg.norm(d["rot"].astype(float) - 128, axis=1) > 100).all()   # unit quaternions survive


# ---------- manifest ------------------------------------------------------------------------------------------------
def manifest_dict(**over):
    d = {"place": "room", "captures": [{"id": "b", "date": "2026-02-01", "video": "b.mp4", "objects": ["Black Wok"]},
                                       {"id": "a", "date": "2026-01-01", "video": "a.mp4"}],
         "clips": [{"id": "k", "capture": "a", "start": 1, "end": 3, "title": "t", "people": ["Alex"]}]}
    return d | over


def test_manifest_sorts_by_date_and_normalises_names():
    m = parse_manifest(manifest_dict(), Path("/x")).value
    assert [c.id for c in m.captures] == ["a", "b"] and m.captures[0].when == datetime(2026, 1, 1)
    assert m.captures[1].objects == ("black_wok",) and m.clips[0].people == ("alex",)
    assert m.captures[0].video == str(Path("/x/a.mp4").resolve())


def test_same_day_visits_sort_by_time_and_separate_clips_need_no_end():
    d = manifest_dict(captures=[{"id": "late", "when": "2026-11-18T21:20", "video": "c.mp4"},
                                {"id": "early", "when": "2026-11-18T17:08", "video": "a.mp4"}],
                      clips=[{"id": "k", "capture": "early", "video": "clip.mp4", "title": "t"}])
    m = parse_manifest(d, Path("/x")).value
    assert [c.id for c in m.captures] == ["early", "late"]
    assert [stamp(c.when) for c in m.captures] == ["2026-11-18T17:08", "2026-11-18T21:20"]
    assert stamp(datetime(2026, 1, 1)) == "2026-01-01"
    assert m.clips[0].end is None and m.clips[0].video == str(Path("/x/clip.mp4").resolve())
    no_end = manifest_dict(clips=[{"id": "k", "capture": "a", "start": 1, "title": "t"}])
    assert "needs an end" in parse_manifest(no_end, Path("/x")).message
    twins = manifest_dict(captures=[{"id": "a", "date": "2026-01-01", "video": "a"},
                                    {"id": "b", "date": "2026-01-01", "video": "b"}], clips=[])
    assert "same time" in parse_manifest(twins, Path("/x")).message


def test_all_visits_must_give_the_same_frame_size():
    assert isinstance(same_frame_size({"a": (1080, 1920), "b": (1080, 1920)}), Ok)
    r = same_frame_size({"a": (1080, 1920), "b": (1920, 1080)})
    assert isinstance(r, Err) and "orientation" in r.message


def test_manifest_reports_every_problem():
    bad = manifest_dict(clips=[{"id": "Bad Id", "capture": "zzz", "start": 5, "end": 1, "title": "t"}])
    r = parse_manifest(bad, Path("/x"))
    assert isinstance(r, Err)
    for part in ("bad id", "unknown capture", "ends before"):
        assert part in r.message
    assert isinstance(parse_manifest({"place": "x"}, Path("/x")), Err)    # missing captures -> Err, not a crash
