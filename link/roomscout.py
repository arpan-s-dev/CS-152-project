"""The PC end of Room Scout: live feed from the phone, and a copy of everything it records.

  python link/roomscout.py live              start the app over adb, open the live page, save recordings as they happen
  python link/roomscout.py sync              copy every recording that is on the phone but not (completely) here
  python link/roomscout.py report <session>  what a recording contains and how good it is
  python link/roomscout.py export <session> <out_dir>   COLMAP text model with the measured positions and lens

Recordings land in captures/live/<session>/. The newest pictures and numbers are always in captures/live/latest.jpg (main
lens), latest_wide.jpg (ultra-wide) and state.json, so they can be looked at while the phone is recording.

Functional core (pure functions, tested in test_roomscout.py), then a small imperative shell at the bottom."""
from __future__ import annotations

import http.client
import json
import math
import os
import secrets
import subprocess
import sys
import threading
import time
from functools import reduce
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Iterable, NamedTuple

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "captures" / "live"
APP = "edu.cs152.roomscout"
PHONE_PORT, PAGE_PORT = 8160, 8161


# ---------- pure core ---------------------------------------------------------------------------------------------
def parse_devices(text: str) -> list[str]:
    """`adb devices` -> serials that are ready, USB first (it is faster and steadier than wireless debugging)."""
    rows = [l.split() for l in text.splitlines()[1:] if l.strip()]
    ready = [r[0] for r in rows if len(r) > 1 and r[1] == "device"]
    return sorted(ready, key=lambda s: ("_adb-tls" in s or ":" in s, s))


def parse_lines(text: str) -> list[dict]:
    """JSON lines -> records; a half-written last line is skipped, not an error."""
    def one(l: str) -> dict | None:
        try:
            v = json.loads(l)
            return v if isinstance(v, dict) else None
        except json.JSONDecodeError:
            return None
    return [r for r in map(one, text.splitlines()) if r]


def frames_of(events: Iterable[dict]) -> list[dict]:
    return [e for e in events if e.get("type") == "frame"]


def files_of(frame: dict) -> list[str]:
    return [frame["name"], *([frame["depth"]] if frame.get("depth") else []), *([frame["wide"]["name"]] if frame.get("wide") else [])]


def missing(remote: Iterable[dict], have: dict[str, int]) -> list[str]:
    """Files whose size here differs from the phone's."""
    return [r["name"] for r in remote if have.get(r["name"]) != r["bytes"]]


class Pose(NamedTuple):
    t: tuple[float, float, float]
    q: tuple[float, float, float, float]      # x, y, z, w


def pose_of(p: list[float]) -> Pose:
    return Pose(tuple(p[:3]), tuple(p[3:7]))


def rotation(q: tuple[float, float, float, float]) -> list[list[float]]:
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def quaternion(R: list[list[float]]) -> tuple[float, float, float, float]:
    """Rotation matrix -> (w, x, y, z), the order COLMAP wants."""
    t = R[0][0] + R[1][1] + R[2][2]
    if t > 0:
        s = math.sqrt(t + 1) * 2
        return (s / 4, (R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s)
    i = max(range(3), key=lambda k: R[k][k])
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1 + R[i][i] - R[j][j] - R[k][k]) * 2
    v = [0.0, 0.0, 0.0]
    v[i], v[j], v[k] = s / 4, (R[j][i] + R[i][j]) / s, (R[k][i] + R[i][k]) / s
    return ((R[k][j] - R[j][k]) / s, *v)


def to_colmap(p: Pose) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """ARCore camera->world (OpenGL axes) -> COLMAP world->camera (x right, y down, z forward): (qw qx qy qz), (tx ty tz)."""
    R = rotation(p.q)
    cv = [[R[r][0], -R[r][1], -R[r][2]] for r in range(3)]                      # same camera, OpenCV axes
    w2c = [[cv[c][r] for c in range(3)] for r in range(3)]                      # transpose = inverse rotation
    t = tuple(-sum(w2c[r][c] * p.t[c] for c in range(3)) for r in range(3))
    return quaternion(w2c), t


def colmap_model(frames: list[dict]) -> dict[str, str]:
    """Frames -> COLMAP text files. One camera per distinct lens (ARCore keeps it constant, so normally one)."""
    key = lambda f: (f["k"][4], f["k"][5])
    sizes = sorted({key(f) for f in frames})
    mean = lambda xs: sum(xs) / len(xs)

    def camera(i: int, size: tuple) -> str:
        ks = [f["k"] for f in frames if key(f) == size]
        fx, fy, cx, cy = (mean([k[j] for k in ks]) for j in range(4))
        return f"{i} PINHOLE {int(size[0])} {int(size[1])} {fx:.4f} {fy:.4f} {cx:.4f} {cy:.4f}\n"

    def image(n: int, f: dict) -> str:
        q, t = to_colmap(pose_of(f["pose"]))
        return f"{n} {' '.join(f'{v:.9f}' for v in (*q, *t))} {sizes.index(key(f)) + 1} {f['name']}\n\n"
    return {"cameras.txt": "".join(camera(i + 1, s) for i, s in enumerate(sizes)),
            "images.txt": "".join(image(n + 1, f) for n, f in enumerate(frames)),
            "points3D.txt": ""}


def dist(a: Pose, b: Pose) -> float:
    return math.dist(a.t, b.t)


def jumps(frames: list[dict], metres: float = 0.5, seconds: float = 1.0) -> list[str]:
    """Places where the phone's position leapt (ARCore found itself again): the two sides may not line up."""
    pairs = zip(frames, frames[1:])
    return [b["name"] for a, b in pairs
            if dist(pose_of(a["pose"]), pose_of(b["pose"])) > metres and (b["t"] - a["t"]) / 1e9 < seconds]


def summary(events: list[dict]) -> dict:
    fr = frames_of(events)
    states = [e for e in events if e.get("type") == "state"]
    mid = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
    walk = sum(dist(pose_of(a["pose"]), pose_of(b["pose"])) for a, b in zip(fr, fr[1:]))
    return {"frames": len(fr), "seconds": round((fr[-1]["t"] - fr[0]["t"]) / 1e9, 1) if len(fr) > 1 else 0,
            "walked_m": round(walk, 1), "with_depth": sum(bool(f.get("depth")) for f in fr),
            "with_wide": sum(bool(f.get("wide")) for f in fr), "wide_picture": next((f["wide"]["size"] for f in fr if f.get("wide")), None),
            "wide_offset_ms_worst": max((abs(f["wide"]["dt_ms"]) for f in fr if f.get("wide")), default=None),
            "blur_px_median": mid([f["blur_px"] for f in fr]), "blurry": sum(f["blur_px"] > 3 for f in fr),
            "exposure_ms_median": (mid([f["exposure_ns"] for f in fr]) or 0) / 1e6, "iso_median": mid([f["iso"] for f in fr]),
            "lost_seconds": sum(s.get("tracking") != "TRACKING" for s in states), "jumps": jumps(fr),
            "picture": fr[0]["k"][4:6] if fr else None, "focal_px": round(fr[0]["k"][0], 1) if fr else None,
            "coverage_percent": (states[-1].get("coverage") or {}).get("percent") if states else None,
            "errors": [e.get("what") for e in events if e.get("type") == "error"]}


def link_state(last_ok: float, now: float, ever: bool) -> str:
    return "linked" if now - last_ok < 2.0 else ("lost" if ever else "waiting")


def same_site(host: str | None, content_type: str | None) -> bool:
    """The page's own requests only: blocks other web sites from pressing the record button through the browser."""
    return host in (f"localhost:{PAGE_PORT}", f"127.0.0.1:{PAGE_PORT}") and (content_type or "").startswith("application/json")


# ---------- imperative shell: adb, the phone, files ------------------------------------------------------------------
def adb_path() -> str:
    sdk = os.environ.get("ANDROID_HOME") or os.path.join(os.environ.get("LOCALAPPDATA", ""), "Android", "Sdk")
    p = Path(sdk) / "platform-tools" / ("adb.exe" if os.name == "nt" else "adb")
    return str(p) if p.exists() else "adb"


def adb(*args: str, device: str | None = None, timeout: int = 30) -> str:
    cmd = [adb_path(), *(["-s", device] if device else []), *args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout


class Refused(ConnectionError):
    """The app does not know this pairing code (it was opened by hand before it was ever paired)."""


class Phone:
    """Requests to the app through adb's tunnel (USB, or encrypted wireless debugging)."""

    def __init__(self, code: str, port: int = PHONE_PORT):
        self.code, self.port = code, port

    def open(self, path: str, method: str = "GET", body: dict | None = None, timeout: float = 5.0):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        data = json.dumps(body).encode() if body is not None else None
        c.request(method, path, body=data, headers={"X-Pair": self.code, "Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            c.close()
            raise (Refused if r.status in (403, 429) else ConnectionError)(f"phone answered {r.status}")
        return r

    def json(self, path: str, method: str = "GET", body: dict | None = None, timeout: float = 5.0):
        return json.loads(self.open(path, method, body, timeout).read())

    def download(self, session: str, name: str, to: Path) -> int:
        r, tmp = self.open(f"/file/{session}/{name}", timeout=30), to.with_name(to.name + ".part")
        with open(tmp, "wb") as fh:
            while chunk := r.read(1 << 16):
                fh.write(chunk)
        os.replace(tmp, to)
        return to.stat().st_size


def sizes_in(folder: Path) -> dict[str, int]:
    return {p.name: p.stat().st_size for p in folder.iterdir() if p.is_file()} if folder.exists() else {}


def fetch_session(phone: Phone, session: str, log: Callable[[str], None] = print) -> bool:
    """Copy whatever is missing or different; True when everything matches the phone."""
    folder = OUT / session
    folder.mkdir(parents=True, exist_ok=True)
    remote = phone.json(f"/list/{session}", timeout=10)
    todo = missing(remote, sizes_in(folder))
    for n in todo:
        phone.download(session, n, folder / n)
    left = missing(phone.json(f"/list/{session}", timeout=10), sizes_in(folder))
    log(f"{session}: {len(remote)} files, copied {len(todo)}, {'complete' if not left else f'{len(left)} still missing'}")
    return not left


class Live:
    """The running link: threads that follow the phone, and the newest things they saw."""

    def __init__(self, phone: Phone, pair: Callable[[], None] = lambda: None):
        self.phone, self.state, self.saved = phone, {}, 0
        self.pair, self.paired_at = pair, time.time()
        self.jpeg: dict[str, bytes] = {"live": b"", "wide": b""}
        self.last_ok, self.ever, self.stop = 0.0, False, threading.Event()
        self.cond = threading.Condition()

    def now(self) -> dict:
        return {**self.state, "link": link_state(self.last_ok, time.time(), self.ever), "saved_on_pc": self.saved}

    def follow_state(self) -> None:
        written = 0.0
        while not self.stop.wait(0.25):
            try:
                self.state, self.last_ok, self.ever = self.phone.json("/status", timeout=2), time.time(), True
            except (OSError, ValueError, http.client.HTTPException):
                if time.time() - max(self.last_ok, self.paired_at) > 12:      # closed, or opened with another code: pair again
                    self.paired_at = time.time()
                    self.pair()
            if time.time() - written > 1:
                written = time.time()
                write(OUT / "state.json", json.dumps(self.now(), indent=1).encode())

    def follow_pictures(self, lens: str = "live") -> None:
        file = OUT / ("latest.jpg" if lens == "live" else "latest_wide.jpg")
        while not self.stop.is_set():
            try:
                r = self.phone.open(f"/{lens}.mjpg", timeout=6)
                written = 0.0
                for jpg in mjpeg_parts(r):
                    with self.cond:
                        self.jpeg[lens] = jpg
                        self.cond.notify_all()
                    if time.time() - written > 1:
                        written = time.time()
                        write(file, jpg)
                    if self.stop.is_set():
                        return
            except (OSError, ValueError, http.client.HTTPException):
                self.stop.wait(1)

    def follow_recording(self) -> None:
        while not self.stop.wait(0.3):
            sid = self.state.get("session")
            if not sid:
                continue
            try:
                self.copy_live(sid)
            except (OSError, ValueError, http.client.HTTPException):
                self.stop.wait(1)

    def copy_live(self, sid: str) -> None:
        folder = OUT / sid
        folder.mkdir(parents=True, exist_ok=True)
        seen, self.saved, live = 0, 0, True
        print(f"recording {sid} -> {folder}", flush=True)
        while live and not self.stop.is_set():
            r = self.phone.open(f"/events?session={sid}&from={seen}", timeout=6)
            live, text = r.headers.get("X-Open") == "true", r.read().decode()
            lines = text.splitlines()
            seen += len(lines)
            for f in frames_of(parse_lines(text)):
                for n in files_of(f):
                    self.phone.download(sid, n, folder / n)
                self.saved += 1
            if lines and self.saved and self.saved % 25 == 0:
                print(f"  {self.saved} frames here, coverage {(self.state.get('coverage') or {}).get('percent')}%", flush=True)
        time.sleep(1.5)                                      # the phone closes its files, then everything is compared
        fetch_session(self.phone, sid)
        print(json.dumps(summary(parse_lines((folder / "events.jsonl").read_text())), indent=1), flush=True)

    def pictures(self, lens: str):
        seen = None
        while not self.stop.is_set():
            with self.cond:
                self.cond.wait(5)
                jpg = self.jpeg[lens]
            if jpg is not seen:
                seen = jpg
                yield jpg


def mjpeg_parts(r) -> Iterable[bytes]:
    """Split a multipart MJPEG response into pictures (each part states its length)."""
    size = None
    while True:
        line = r.readline(1024)
        if not line:
            return
        low = line.strip().lower()
        if low.startswith(b"content-length:"):
            size = int(low.split(b":")[1])
        elif not low and size:
            yield r.read(size)
            size = None


def write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    for _ in range(20):                                     # Windows: someone may be reading the old file right now
        try:
            return os.replace(tmp, path)
        except PermissionError:
            time.sleep(0.05)


def make_handler(live: Live) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store")):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, data: object, status: int = 200) -> None:
            self.send(status, json.dumps(data).encode(), "application/json")

        def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self.send(200, (HERE / "live.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/state":
                return self.send_json(live.now())
            if path == "/map":
                try:
                    return self.send_json(live.phone.json("/map", timeout=2))
                except (OSError, ValueError, http.client.HTTPException):
                    return self.send_json({"error": "no phone"}, 503)
            if path in ("/live.mjpg", "/wide.mjpg"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    for jpg in live.pictures(path[1:5]):
                        if jpg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg) + jpg + b"\r\n")
                except OSError:
                    pass
                return None
            return self.send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:  # noqa: N802
            if not same_site(self.headers.get("Host"), self.headers.get("Content-Type")) or self.path not in ("/say", "/record"):
                return self.send_json({"error": "not allowed"}, 403)
            try:
                body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 4096)) or b"{}")
                return self.send_json(live.phone.json(self.path, "POST", body))
            except (OSError, ValueError, http.client.HTTPException):
                return self.send_json({"error": "no phone"}, 503)

        def log_message(self, *a) -> None:
            pass
    return Handler


def start_app(code: str) -> str | None:
    """Tunnel to the phone (USB if plugged in, else wireless debugging) and open the app with our pairing code."""
    devices = parse_devices(adb("devices"))
    if not devices:
        return None
    d = devices[0]
    adb("forward", f"tcp:{PHONE_PORT}", f"tcp:{PHONE_PORT}", device=d)
    adb("shell", "am", "start", "-n", f"{APP}/.CaptureActivity", "--es", "code", code, device=d)
    return d


def connect() -> tuple[str, Phone]:
    code = f"{secrets.randbelow(1_000_000):06d}"
    d = start_app(code)
    if d is None:
        sys.exit("No phone found. Plug it in, turn on USB debugging, and tap Allow on the phone.")
    return d, Phone(code)


def cmd_live() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device, phone = connect()
    live = Live(phone, pair=lambda: start_app(phone.code))
    for job in (live.follow_state, live.follow_pictures, lambda: live.follow_pictures("wide"), live.follow_recording):
        threading.Thread(target=job, daemon=True).start()
    how = "wireless debugging" if "_adb-tls" in device or ":" in device else "USB"
    print(f"linked over {how}. Live page: http://localhost:{PAGE_PORT}/", flush=True)
    try:
        ThreadingHTTPServer(("127.0.0.1", PAGE_PORT), make_handler(live)).serve_forever()
    except KeyboardInterrupt:
        live.stop.set()


def cmd_sync() -> None:
    _, phone = connect()
    for _ in range(40):
        try:
            for s in phone.json("/sessions"):
                fetch_session(phone, s["id"])
            return
        except (OSError, ValueError, http.client.HTTPException):
            time.sleep(0.5)
    sys.exit("The phone did not answer. Open Room Scout on it and try again.")


def load(session: str) -> list[dict]:
    return parse_lines((OUT / session / "events.jsonl").read_text(encoding="utf-8"))


def cmd_export(session: str, out: str) -> None:
    have = sizes_in(OUT / session)
    frames = [f for f in frames_of(load(session)) if f["name"] in have]
    files = colmap_model(frames)
    Path(out).mkdir(parents=True, exist_ok=True)
    reduce(lambda _, kv: write(Path(out) / kv[0], kv[1].encode()), files.items(), None)
    print(f"{len(frames)} frames -> {out}")


def main(argv: list[str]) -> None:
    match argv:
        case ["live"]: cmd_live()
        case ["sync"]: cmd_sync()
        case ["report", session]: print(json.dumps(summary(load(session)), indent=1))
        case ["export", session, out]: cmd_export(session, out)
        case _: print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
