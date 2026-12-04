"""python -m unittest scout/test_scout.py   (pure functions only)"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finish as F  # noqa: E402
import prepare as P  # noqa: E402

MAIN = {"pose_rotation": [0.70710677, -0.70710677, 0.0, 0.0], "pose_translation": [0.0, 0.0, 0.0],
        "intrinsic_calibration": [2841.5, 2847.7, 2029.4, 1533.7, 0.0], "active_array": [4080, 3060]}
WIDE = {"pose_rotation": [0.7069702, -0.7072252, 0.00087559735, -0.0049859313], "pose_translation": [0.0, 0.018830935, 0.0],
        "intrinsic_calibration": [1642.6, 1645.0, 2031.0, 1565.4, 0.0], "active_array": [4080, 3060]}


def frame(i, sharp=100.0, wide=True):
    t = i * 100_000_000
    return {"type": "frame", "i": i, "name": f"f{i:05d}.jpg", "t_cam": t, "sharp": sharp, "blur_px": 1.0,
            "k": [1322.0, 1322.0, 960.0, 540.0, 1920, 1080],
            "wide": {"name": f"f{i:05d}w.jpg", "t_cam": t - 33_000_000, "size": [1920, 1440]} if wide else None}


def csv(n=200):
    rows = [f"{i},{i * 33_000_000},{i * 0.01},1.5,0.0,0.0,0.0,0.0,1.0,TRACKING,1,1,1" for i in range(n)]
    return "t_ns,t_cam_ns,tx,ty,tz,qx,qy,qz,qw,tracking,exposure_ns,iso,focus_diopters\n" + "\n".join(rows)


class Scout(unittest.TestCase):
    def test_positions_are_interpolated_between_camera_frames(self):
        tr = P.read_track(csv())
        T = tr.at(50_000_000)
        self.assertAlmostEqual(T[0, 3], 0.01 * 50 / 33, places=6)
        self.assertIsNone(tr.at(10**15))

    def test_lost_moments_are_left_out(self):
        text = csv(3) + "\n99,99000000,,,,,,,,PAUSED,1,1,1\n"
        self.assertEqual(len(P.read_track(text).t), 3)

    def test_camera_axes(self):
        T = P.c2w_cv([0, 0, 0], [0, 0, 0, 1])                    # ARCore looks along -z with +y up
        np.testing.assert_allclose(T[:3, :3] @ [0, 0, 1], [0, 0, -1], atol=1e-9)
        np.testing.assert_allclose(T[:3, :3] @ [0, 1, 0], [0, -1, 0], atol=1e-9)

    def test_slerp_ends_and_middle(self):
        a, b = np.array([0, 0, 0, 1.0]), np.array([0, np.sin(0.5), 0, np.cos(0.5)])
        np.testing.assert_allclose(P.slerp(a, b, 0.0), a)
        np.testing.assert_allclose(P.slerp(a, b, 1.0), b)
        np.testing.assert_allclose(P.slerp(a, b, 0.5), [0, np.sin(0.25), 0, np.cos(0.25)], atol=1e-9)
        np.testing.assert_allclose(P.slerp(a, -b, 0.5), [0, np.sin(0.25), 0, np.cos(0.25)], atol=1e-9)

    def test_rig_is_a_small_shift_and_nearly_no_turn(self):
        R = P.rig(MAIN, WIDE)
        angle = np.degrees(np.arccos(np.clip((np.trace(R[:3, :3]) - 1) / 2, -1, 1)))
        self.assertLess(angle, 2.0)                               # both lenses look the same way
        self.assertAlmostEqual(float(np.linalg.norm(R[:3, 3])), 0.0188, places=3)   # 19 mm apart
        np.testing.assert_allclose(P.rig(MAIN, MAIN), np.eye(4), atol=1e-6)

    def test_lens_scales_with_the_picture(self):
        fx, fy, cx, cy = P.lens_at(WIDE, [1920, 1440])
        self.assertAlmostEqual(fx, 1642.6 * 1920 / 4080, places=3)
        self.assertTrue(940 < cx < 970 and 700 < cy < 750)
        _, _, _, cy2 = P.lens_at(MAIN, [1920, 1080])              # 16:9 is cut evenly from the 4:3 sensor
        self.assertTrue(520 < cy2 < 560)

    def test_blurry_pictures_are_judged_against_their_neighbours(self):
        shots = [P.Shot(str(i), "m", i, i, s) for i, s in enumerate([100, 100, 40, 100, 100, 100])]
        self.assertEqual(P.sharp_enough(shots), [0, 1, 3, 4, 5])
        dull = [P.Shot(str(i), "m", i, i, 5.0) for i in range(6)]   # a plain wall is never sharp, and that is fine
        self.assertEqual(len(P.sharp_enough(dull)), 6)

    def test_plan_pairs_both_lenses_and_skips_missing_files(self):
        ev = [frame(i) for i in range(1, 20)] + [frame(20, wide=False)]
        have = {f"f{i:05d}.jpg" for i in range(1, 21)} | {f"f{i:05d}w.jpg" for i in range(1, 15)}
        items = P.plan(ev, have, {"wide": {"main": MAIN, "wide": WIDE}}, P.read_track(csv()))
        self.assertEqual(sum(r["lens"] == "m" for r in items), 20)
        self.assertEqual(sum(r["lens"] == "w" for r in items), 14)
        json.dumps(items)

    def test_the_wide_picture_gets_its_own_moment(self):
        items = P.plan([frame(10)], {"f00010.jpg", "f00010w.jpg"}, {"wide": {"main": MAIN, "wide": MAIN}}, P.read_track(csv()))
        m, w = (np.array(next(r for r in items if r["lens"] == k)["c2w"]) for k in "mw")
        self.assertAlmostEqual(m[0, 3] - w[0, 3], 0.01, places=5)     # 33 ms earlier = one step of the walk


    def test_alignment_finds_metres_and_gravity_despite_drift(self):
        rnd = np.random.default_rng(5)
        a = rnd.normal(size=(300, 3))
        ang = 0.7
        R = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
        b = 2.5 * a @ R.T + [1, 2, 3] + rnd.normal(scale=0.01, size=a.shape)
        b[:30] += rnd.normal(scale=3.0, size=(30, 3))                # a tenth of the positions are badly wrong
        T, d = F.align(a, b)
        self.assertAlmostEqual(float(np.cbrt(np.linalg.det(T[:3, :3]))), 2.5, places=2)
        np.testing.assert_allclose(T[:3, 3], [1, 2, 3], atol=0.02)
        self.assertLess(np.median(d), 0.03)

    def test_colmap_text_round_trip(self):
        import math
        a = 0.6
        q = (math.cos(a / 2), 0.0, math.sin(a / 2), 0.0)             # world -> camera, as COLMAP stores it
        c = np.array([1.0, -2.0, 0.5])
        t = -P.rot([q[1], q[2], q[3], q[0]]) @ c
        text = "# head\n1 " + " ".join(repr(float(v)) for v in (*q, *t)) + " 2 s0m_00001.jpg\n1 2 -1\n"
        T, cam = F.parse_images(text)["s0m_00001.jpg"]
        self.assertEqual(cam, 2)
        np.testing.assert_allclose(T[:3, 3], c, atol=1e-9)
        np.testing.assert_allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-9)
        self.assertEqual(F.parse_cameras("# x\n1 SIMPLE_RADIAL 1920 1080 1322 960 540 0.01\n")[1]["params"][0], 1322)

    def test_a_second_recording_gets_its_own_picture_names(self):
        items = P.plan([frame(10)], {"f00010.jpg", "f00010w.jpg"}, {"wide": {"main": MAIN, "wide": MAIN}}, P.read_track(csv()), "s1")
        self.assertEqual(sorted(r["name"] for r in items), ["s1m_00010.jpg", "s1w_00010.jpg"])

    def test_visits_come_oldest_first_and_an_old_spec_is_one_visit(self):
        one = F.visits_of({"when": "2026-11-24T16:23", "note": "n", "objects": ["sofa"]})
        self.assertEqual([(v["id"], v["prefix"], v["data"], v["result"]) for v in one], [("v1", "s0", "scene", "result")])
        two = F.visits_of({"visits": [{"id": "v2", "prefix": "s0", "when": "2026-11-30T15:31"},
                                      {"id": "v1", "prefix": "s1", "when": "2026-11-30T15:06"}]})
        self.assertEqual([(v["id"], v["data"], v["result"]) for v in two],
                         [("v1", "dates/v1", "results/v1"), ("v2", "dates/v2", "results/v2")])

    def test_a_sideways_camera_is_turned_upright(self):
        up = np.array([0.0, -1.0, 0.0])                                 # COLMAP's frame: y points down
        side = np.eye(4)
        side[:3, :3] = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]).T  # the phone upright: sensor turned 90 degrees
        side[:3, 3] = [1, 2, 3]
        out = F.upright(side, up)
        np.testing.assert_allclose(out[:3, 1], -up, atol=1e-12)        # picture down = world down
        np.testing.assert_allclose(out[:3, 2], side[:3, 2], atol=1e-12)  # same view direction and place
        np.testing.assert_allclose(out[:3, 3], side[:3, 3])
        np.testing.assert_allclose(np.cross(out[:3, 0], out[:3, 1]), out[:3, 2], atol=1e-12)   # right-handed

    def test_spots_are_views_every_visit_filmed(self):
        up = np.array([0.0, -1.0, 0.0])

        def cam(x: float, z: float, look: tuple) -> np.ndarray:
            T = np.eye(4)
            f = np.array(look, float) / np.linalg.norm(look)
            T[:3, :3] = F.upright(np.c_[np.zeros((4, 2)), np.r_[f, 0], np.r_[0, 0, 0, 1]], up)[:3, :3]
            T[:3, 3] = [x, 0, z]
            return T
        later = np.stack([cam(-3, 0, (1, 0, 0)),          # 0: from the left wall, across the room
                          cam(-2.98, 0, (1, 0.02, 0)),    # 1: nearly the same view as 0
                          cam(3, 0, (-1, 0, 0)),          # 2: from the right wall, across the room
                          cam(0, -3, (0, 0, -1)),         # 3: faces the wall behind it
                          cam(0, 3, (0, 0, -1))])         # 4: across the room, but the earlier visit never filmed it
        earlier = np.stack([cam(x, z, look) for x, z, look in
                            [(-3.01, 0, (1, 0, 0)), (-3.05, 0.1, (1, 0, 0.1)), (-2.9, 0, (1, 0.05, 0)),
                             (3.02, 0, (-1, 0, 0)), (2.95, 0.1, (-1, 0, 0.1)), (3.1, 0, (-1, 0.05, 0)),
                             (0, -3.01, (0, 0, -1)), (0.1, -3, (0, 0, -1)), (0, -2.9, (0.1, 0, -1)),
                             (0, 3.01, (0, 0, -1))]])                 # only one picture near 4: too few to trust
        picks = F.pick_spots([earlier], later, up, k=4, near=0.5)
        self.assertEqual(sorted(picks), [0, 2])                         # 1 repeats 0; 3 shows a wall; 4 is barely seen

    def test_walk_keep_drops_jumps_and_flips(self):
        import december_scene as D
        n = 30
        c = np.c_[np.linspace(0, 0.6, n), np.zeros(n), np.zeros(n)]     # a straight walk, 0.02 rooms per frame
        f = np.tile([1.0, 0.0, 0.0], (n, 1))
        num = np.arange(n)
        self.assertTrue(D.walk_keep(c, f, num).all())
        c2, f2 = c.copy(), f.copy()
        c2[10] += [0, 0.5, 0]                                           # a camera half a room off the path
        f2[20] = [-1.0, 0.0, 0.0]                                       # a camera turned round
        keep = D.walk_keep(c2, f2, num)
        self.assertFalse(keep[10] or keep[20])
        self.assertTrue(keep[:10].all() and keep[11:20].all() and keep[21:].all())
        short = D.walk_keep(c2[:14], f2[:14], num[:14])                 # 11..13 is a run of 3: too short to trust
        self.assertFalse(short[11:].any())
        self.assertTrue(D.walk_keep(c[::3], f[::3], num[::3]).all())   # skipped frame numbers allow longer steps


if __name__ == "__main__":
    unittest.main()
