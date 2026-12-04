"""python -m unittest link/test_roomscout.py   (no phone needed: a fake phone answers the requests)"""
import http.client
import json
import math
import random
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roomscout as R  # noqa: E402


def frame(i, t=(0.0, 0.0, 0.0), q=(0.0, 0.0, 0.0, 1.0), depth=True):
    return {"type": "frame", "i": i, "name": f"f{i:05d}.jpg", "t": i * 200_000_000, "pose": [*t, *q],
            "k": [1500.0, 1500.0, 960.0, 540.0, 1920, 1080], "exposure_ns": 10_000_000, "iso": 400, "blur_px": 0.5,
            "depth": f"f{i:05d}.d16" if depth else None}


class Core(unittest.TestCase):
    def test_usb_comes_before_wireless(self):
        text = "List of devices attached\nadb-X._adb-tls-connect._tcp\tdevice\nUSB1\tdevice\nUSB2\tunauthorized\n\n"
        self.assertEqual(R.parse_devices(text), ["USB1", "adb-X._adb-tls-connect._tcp"])

    def test_half_written_lines_are_skipped(self):
        self.assertEqual([e["i"] for e in R.frames_of(R.parse_lines(json.dumps(frame(1)) + "\n{\"type\": \"fra"))], [1])

    def test_a_frame_lists_all_its_files(self):
        f = {**frame(1), "wide": {"name": "f00001w.jpg", "dt_ms": 3.0, "size": [1920, 1440]}}
        self.assertEqual(R.files_of(f), ["f00001.jpg", "f00001.d16", "f00001w.jpg"])
        self.assertEqual(R.files_of(frame(2, depth=False)), ["f00002.jpg"])
        self.assertEqual(R.summary([f])["with_wide"], 1)

    def test_missing_compares_sizes(self):
        self.assertEqual(R.missing([{"name": "a", "bytes": 3}, {"name": "b", "bytes": 4}], {"a": 3, "b": 1}), ["b"])

    def test_a_camera_looking_along_minus_z_is_the_identity_flipped(self):
        q, t = R.to_colmap(R.Pose((1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0)))
        # a point one metre ahead (z = 2) must land at COLMAP camera depth +1, and a point above must have negative y
        self.assertTrue(close(self.project(q, t, (1.0, 2.0, 2.0)), (0, 0, 1)))
        self.assertTrue(close(self.project(q, t, (1.0, 3.0, 2.0)), (0, -1, 1)))

    def test_round_trip_for_random_poses(self):
        rnd = random.Random(3)
        for _ in range(200):
            q = [rnd.gauss(0, 1) for _ in range(4)]
            n = math.sqrt(sum(v * v for v in q))
            p = R.Pose(tuple(rnd.uniform(-5, 5) for _ in range(3)), tuple(v / n for v in q))
            cq, ct = R.to_colmap(p)
            self.assertTrue(close(self.project(cq, ct, p.t), (0, 0, 0)))            # the camera sits at its own origin
            ahead = [p.t[r] - R.rotation(p.q)[r][2] for r in range(3)]              # OpenGL looks along -z
            self.assertTrue(close(self.project(cq, ct, ahead), (0, 0, 1)))

    def test_model_has_one_camera_and_every_frame(self):
        m = R.colmap_model([frame(1), frame(2, (0.1, 0, 0))])
        self.assertEqual(len(m["cameras.txt"].splitlines()), 1)
        self.assertEqual([l.split()[-1] for l in m["images.txt"].splitlines() if l], ["f00001.jpg", "f00002.jpg"])

    def test_summary_finds_jumps_and_blur(self):
        ev = [frame(1), frame(2, (0.1, 0, 0)), frame(3, (2.0, 0, 0), depth=False), {**frame(4, (2.1, 0, 0)), "blur_px": 9.0},
              {"type": "state", "tracking": "PAUSED", "coverage": {"percent": 40}}]
        s = R.summary(ev)
        self.assertEqual((s["frames"], s["jumps"], s["blurry"], s["with_depth"], s["lost_seconds"], s["coverage_percent"]),
                         (4, ["f00003.jpg"], 1, 3, 1, 40))
        self.assertEqual(R.summary([])["frames"], 0)

    def test_link_states_and_same_site(self):
        self.assertEqual([R.link_state(9, 10, True), R.link_state(0, 10, True), R.link_state(0, 10, False)], ["linked", "lost", "waiting"])
        self.assertTrue(R.same_site("localhost:8161", "application/json"))
        self.assertFalse(R.same_site("evil.example", "application/json"))
        self.assertFalse(R.same_site("localhost:8161", "text/plain"))

    @staticmethod
    def project(q, t, x):
        w, a, b, c = q
        m = R.rotation((a, b, c, w))
        return tuple(sum(m[r][k] * x[k] for k in range(3)) + t[r] for r in range(3))


def close(a, b, eps=1e-6):
    return all(abs(x - y) < eps for x, y in zip(a, b))


class FakePhone(BaseHTTPRequestHandler):
    files = {"session.json": b"{}", "f00001.jpg": b"\xff\xd8one", "f00001.d16": b"d", "f00002.jpg": b"\xff\xd8two", "f00002.d16": b"dd"}
    lines = [json.dumps(frame(1)), json.dumps(frame(2, (0.1, 0, 0))), json.dumps({"type": "end"})]
    open_flag, said = True, []

    def do_GET(self):  # noqa: N802
        if self.headers.get("X-Pair") != "123456":
            return self.out(403, b"{}")
        p = self.path.split("?")[0]
        if p == "/status":
            return self.out(200, json.dumps({"session": "s1", "recording": True, "coverage": {"percent": 12}}).encode())
        if p == "/events":
            start = int(self.path.split("from=")[1])
            body = "".join(l + "\n" for l in self.lines[start:]).encode()
            still = FakePhone.open_flag and start == 0
            return self.out(200, body, still)
        if p == "/list/s1":
            everything = {**self.files, "events.jsonl": "".join(l + "\n" for l in self.lines).encode()}
            return self.out(200, json.dumps([{"name": k, "bytes": len(v)} for k, v in everything.items()]).encode())
        if p.startswith("/file/s1/"):
            name = p.rsplit("/", 1)[1]
            return self.out(200, "".join(l + "\n" for l in self.lines).encode() if name == "events.jsonl" else self.files[name])
        if p == "/live.mjpg":
            self.send_response(200)
            self.end_headers()
            for b in (b"\xff\xd8A", b"\xff\xd8BB"):
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(b) + b + b"\r\n")
            return None
        return self.out(404, b"{}")

    def do_POST(self):  # noqa: N802
        FakePhone.said.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.out(200, b'{"ok": true}')

    def out(self, status, body, is_open=False):
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Open", "true" if is_open else "false")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


class Shell(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakePhone)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.phone = R.Phone("123456", self.server.server_address[1])
        self.tmp = tempfile.TemporaryDirectory()
        R.OUT = Path(self.tmp.name)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def test_wrong_code_is_refused(self):
        with self.assertRaises(R.Refused):
            R.Phone("000000", self.phone.port).json("/status")

    def test_a_refused_code_pairs_again_by_itself(self):
        calls = []
        live = R.Live(R.Phone("000000", self.phone.port), pair=lambda: calls.append(1))
        live.paired_at = time.time() - 60
        t = threading.Thread(target=live.follow_state, daemon=True)
        t.start()
        time.sleep(1.2)
        live.stop.set()
        self.assertEqual(len(calls), 1)                              # once, not on every poll

    def test_a_live_recording_is_copied_completely(self):
        live = R.Live(self.phone)
        live.copy_live("s1")
        have = R.sizes_in(R.OUT / "s1")
        self.assertEqual(live.saved, 2)
        self.assertEqual(R.missing(self.phone.json("/list/s1"), have), [])
        self.assertTrue(R.fetch_session(self.phone, "s1", log=lambda s: None))

    def test_pictures_and_state_reach_the_page_server(self):
        live = R.Live(self.phone)
        threads = [threading.Thread(target=j, daemon=True) for j in (live.follow_state, live.follow_pictures)]
        [t.start() for t in threads]
        page = ThreadingHTTPServer(("127.0.0.1", 0), R.make_handler(live))
        threading.Thread(target=page.serve_forever, daemon=True).start()
        deadline = time.time() + 6
        while time.time() < deadline and not (live.ever and live.jpeg["live"]):
            time.sleep(0.05)
        c = http.client.HTTPConnection("127.0.0.1", page.server_address[1], timeout=5)
        c.request("GET", "/state")
        s = json.loads(c.getresponse().read())
        self.assertEqual((s["link"], s["coverage"]["percent"]), ("linked", 12))
        self.assertIn(live.jpeg["live"], (b"\xff\xd8A", b"\xff\xd8BB"))
        c.request("GET", "/")
        self.assertIn(b"Room Scout", c.getresponse().read())
        c.request("POST", "/say", body=b'{"text":"hi"}', headers={"Content-Type": "text/plain"})
        self.assertEqual(c.getresponse().status, 403)                # another web site cannot send commands
        live.stop.set()
        page.shutdown()
        page.server_close()


if __name__ == "__main__":
    unittest.main()
