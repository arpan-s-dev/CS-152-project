"""Object placement and visit comparison. No GPU and no videos."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from memories.colmap_io import Camera
from memories.objects import Detection, Placed, Thing, back_project, box_depth, compare, group, labels_per_visit, place, project, score_labels


def _load_find_changes():
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "memories" / "tools" / "find_changes.py"
    spec = importlib.util.spec_from_file_location("find_changes", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fc = _load_find_changes()

PIN = Camera(1, "SIMPLE_PINHOLE", 200, 100, (100.0, 100.0, 50.0))


def _c2w(x, y, z, forward=(0, 0, 1)):
    T = np.eye(4)
    f = np.array(forward, float)
    f = f / np.linalg.norm(f)
    # y down is world -Y when forward is +Z and up is +Y: keep a simple axis-aligned camera
    T[:3, 2] = f
    T[:3, 1] = (0, 1, 0) if abs(f[1]) < 0.9 else (0, 0, 1)
    T[:3, 0] = np.cross(T[:3, 1], T[:3, 2])
    T[:3, 3] = (x, y, z)
    return T


def test_a_box_uses_the_depth_of_the_points_in_its_middle():
    uv = np.array([[50, 50], [52, 48], [48, 52], [90, 90]], float)
    z = np.array([4.0, 6.0, 5.0, 20.0])
    assert box_depth(uv, z, (40, 40, 60, 60)) == 5.0
    assert box_depth(uv, z, (0, 0, 5, 5)) is None


def test_the_box_centre_lands_back_on_the_point():
    c2w = np.eye(4)
    uv, z = project(np.array([[0.0, 0.0, 5.0]]), c2w, PIN)
    np.testing.assert_allclose(uv[0], (100, 50))
    back = back_project(uv[0, 0], uv[0, 1], z[0], c2w, PIN)
    np.testing.assert_allclose(back, (0, 0, 5))


def test_one_detection_is_placed_at_the_box_centre():
    c2w = np.eye(4)
    seen = np.array([[0.0, 0.0, 5.0], [0.2, 0.0, 5.0], [-0.2, 0.0, 5.0]])
    det = Detection("d00_000.jpg", "chair", 0.9, (80, 30, 120, 70))
    hit = place(det, "v1", c2w, PIN, seen)
    assert hit is not None and hit.visit == "v1" and hit.label == "chair"
    np.testing.assert_allclose(hit.xyz, (0, 0, 5), atol=1e-6)


def test_nearby_boxes_of_one_label_become_one_object():
    a = np.array([0.0, 0.0, 0.0])
    placed = [Placed("v1", "chair", 0.8, xyz, f"f{i}")
              for i, xyz in enumerate((a, a + 0.1, a + 0.2, a + 5))]
    things = group(placed, radius=0.5, min_frames=2)
    assert len(things) == 1 and things[0].frames == 3


def test_a_spot_the_later_visit_did_not_film_is_not_missing():
    before = [Thing("v1", "laptop", np.array([0.0, 0.0, 1.0]), 4, 0.9)]
    after_cams = np.stack([_c2w(10, 0, 1)])          # looking +z, far from the laptop
    events = compare(before, [], np.zeros((0, 4, 4)), after_cams, radius=0.5, reach=3.0, min_seen=1)
    assert events == []
    looking = np.stack([_c2w(0, 0, 0)])              # at the origin, looking at the laptop on +z
    events = compare(before, [], np.zeros((0, 4, 4)), looking, radius=0.5, reach=3.0, min_seen=1)
    assert events[0]["kind"] == "missing" and events[0]["label"] == "laptop"


def test_labels_are_scored_against_the_hand_list():
    found = labels_per_visit([Thing("v1", "safety vest", np.zeros(3), 3, 0.5)])
    hand = {"v1": ["safety jackets", "dark outside"]}
    s = score_labels(found, hand, {"safety vest": "safety jackets"})
    assert s["found_right"] == 1 and s["missed"] == 0 and s["precision"] == 1.0


def test_a_model_and_two_boxes_report_one_change(tmp_path: Path):
    model = tmp_path / "txt"
    model.mkdir()
    (model / "cameras.txt").write_text("1 SIMPLE_PINHOLE 200 100 100 100 50\n")
    names = ["d00_000.jpg", "d00_001.jpg", "d00_002.jpg", "d01_000.jpg", "d01_001.jpg", "d01_002.jpg"]
    # identity cameras at the origin, looking +z, so the later visit films the chair's spot
    body = "".join(f"{i} 1 0 0 0 0 0 0 1 {name}\n\n" for i, name in enumerate(names, start=1))
    (model / "images.txt").write_text("# cameras\n" + body)
    track = "1 0 2 0 3 0"
    (model / "points3D.txt").write_text(
        f"1 0 0 5 0 0 0 0 {track}\n2 0.2 0 5 0 0 0 0 {track}\n3 -0.2 0 5 0 0 0 0 {track}\n")
    rows = [{"frame": name, "label": "chair", "score": 0.8, "box": [80, 30, 120, 70]}
            for name in names[:3]]
    dets = tmp_path / "d.jsonl"
    dets.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    report = fc.from_model(model, fc.read_detections(dets), [("v1", "d00"), ("v2", "d01")], radius=0.5, reach=8)
    assert report["labels"]["v1"] == ["chair"]
    assert report["changes"][0]["events"][0]["kind"] == "missing"


def test_small_boxes_are_left_out():
    from memories.objects import is_large
    assert is_large((0, 0, 100, 100), 200, 100)            # half the image
    assert not is_large((0, 0, 10, 10), 200, 100)          # 0.5% of the image


def test_a_render_box_is_placed_with_the_render_depth():
    from memories.objects import place_on_depth
    depth = np.full((100, 200), 4.0)
    det = Detection("v1_00.png", "chair", 0.9, (90, 40, 110, 60))   # centred box
    p = place_on_depth(det, "v1", depth, np.eye(4), focal=100.0)
    np.testing.assert_allclose(p.xyz, (0, 0, 4), atol=1e-6)
    assert place_on_depth(det, "v1", np.full((100, 200), np.nan), np.eye(4), 100.0) is None


def test_a_see_through_object_is_placed_at_its_nearest_surface():
    from memories.objects import place_on_depth
    depth = np.full((100, 200), 6.0)                       # the wall behind
    depth[30:70, 88:96] = 2.0                              # a chair leg in front: about a fifth of the box
    det = Detection("v1_00.png", "chair", 0.9, (80, 30, 120, 70))
    assert place_on_depth(det, "v1", depth, np.eye(4), 100.0).xyz[2] == 6.0              # median: the wall
    assert place_on_depth(det, "v1", depth, np.eye(4), 100.0, shrink=0.0, near_pct=5).xyz[2] == 2.0


def test_one_chair_seen_in_many_views_counts_once():
    from memories.objects import counts
    a = np.array([1.0, 0.0, 3.0])
    placed = [Placed("v1", "chair", 0.8, a + 0.01 * i, f"v1_{i:02d}.png") for i in range(6)]
    placed += [Placed("v1", "chair", 0.8, a + 2.0, f"v1_{i:02d}.png") for i in range(3)]
    assert counts(group(placed, radius=0.3, min_frames=2)) == {"v1": {"chair": 2}}


def test_precision_and_recall_from_a_hand_check():
    from memories.objects import precision_recall
    r = precision_recall(true_pos=8, false_pos=2, missed=4)
    assert r["precision"] == 0.8 and r["recall"] == 0.67


def test_change_summary_groups_the_same_label():
    from memories.objects import change_summary
    steps = change_summary([
        {"before": "v1", "after": "v3", "events": [
            {"kind": "missing", "label": "chair"},
            {"kind": "missing", "label": "chair"},
            {"kind": "appeared", "label": "table"},
        ]},
        {"before": "v3", "after": "v4", "events": []},
    ])
    assert steps == [
        {"before": "v1", "after": "v3", "lines": ["2 chairs are missing", "1 table appeared"]},
        {"before": "v3", "after": "v4", "lines": []},
    ]
