"""Backend: serves the viewer, each place's generated data, and the memory-search API.

Routing is a pure-ish function  (method, path, query, headers) -> Response; the http.server handler class is only
the thin adapter that the standard library requires (its OOP API is the framework boundary, not our design)."""
from __future__ import annotations

import json
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import NamedTuple
from urllib.parse import parse_qs, unquote, urlparse

from .config import Config
from .fp import Ok
from .objects import change_summary
from .search import ask

mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("application/octet-stream", ".splat")
mimetypes.add_type("application/octet-stream", ".bin")
mimetypes.add_type("font/woff2", ".woff2")
mimetypes.add_type("text/css", ".css")


class Response(NamedTuple):
    status: int
    headers: tuple[tuple[str, str], ...] = ()
    body: bytes = b""
    file: Path | None = None
    span: tuple[int, int] | None = None      # inclusive byte range of `file` to send


def safe_join(root: Path, rel: str) -> Path | None:
    """Resolve rel under root; None if it escapes root (no ../ tricks) or does not exist as a file."""
    p = (root / unquote(rel).lstrip("/")).resolve()
    return p if p.is_relative_to(root.resolve()) and p.is_file() else None


def parse_range(header: str | None, size: int) -> tuple[int, int] | None:
    """'bytes=100-199' / 'bytes=100-' / 'bytes=-50' -> inclusive (start, end) within size; None if absent/invalid."""
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", (header or "").strip())
    if not m or (not m[1] and not m[2]) or size == 0:
        return None
    if not m[1]:
        start, end = max(0, size - int(m[2])), size - 1
    else:
        start, end = int(m[1]), min(int(m[2]) if m[2] else size - 1, size - 1)
    return (start, end) if start <= end else None


def json_response(data: object, status: int = 200) -> Response:
    return Response(status, (("Content-Type", "application/json"),), json.dumps(data).encode())


def file_response(path: Path | None, range_header: str | None) -> Response:
    if path is None:
        return json_response({"error": "not found"}, 404)
    size = path.stat().st_size
    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    base = (("Content-Type", ctype), ("Accept-Ranges", "bytes"), ("Cache-Control", "no-cache"))
    span = parse_range(range_header, size)
    if span is None:
        return Response(200, base + (("Content-Length", str(size)),), file=path, span=(0, size - 1))
    return Response(206, base + (("Content-Length", str(span[1] - span[0] + 1)),
                                 ("Content-Range", f"bytes {span[0]}-{span[1]}/{size}")), file=path, span=span)


def places(cfg: Config) -> list[dict]:
    def one(scene: Path) -> dict:
        s = json.loads(scene.read_text())
        psnr = [d["quality"]["psnr"] for d in s["dates"] if (d.get("quality") or {}).get("psnr")]
        return {"place": s["place"], "title": s["title"], "dates": len(s["dates"]), "clips": len(s["clips"]),
                "splats": sum(1 for d in s["dates"] if d.get("splat")),
                "first": s["dates"][0].get("date") if s["dates"] else None,
                "last": s["dates"][-1].get("date") if s["dates"] else None,
                "visits": [d.get("date") for d in s["dates"]],
                "frames": sum(d.get("n_frames", 0) for d in s["dates"]),
                "psnr": round(sum(psnr) / len(psnr), 1) if psnr else None,
                "thumb": f"/data/{s['place']}/{s['thumb']}" if s.get("thumb") else None}
    return [one(p) for p in sorted(cfg.work_root.glob("*/viewer_data/scene.json"))]


def object_changes(cfg: Config, place: str) -> dict | None:
    """The saved 3D count for a place, or None when that check has not been run.
    A hand-made demo.json next to it wins, and the answer then says demo: true so the viewer labels it."""
    if not re.fullmatch(r"[a-z][a-z0-9_]*", place or ""):
        return None
    result = cfg.work_root / place / "objects" / "timeline" / "result"
    demo = (result / "demo.json").is_file()
    path = result / ("demo.json" if demo else "objects.json")
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    return {"visits": list(report.get("counts", {})), "counts": report.get("counts", {}),
            "steps": change_summary(report.get("differences", [])), "demo": demo}


def route(cfg: Config, method: str, url: str, headers: dict[str, str]) -> Response:
    u = urlparse(url)
    q = {k: v[0] for k, v in parse_qs(u.query).items()}
    path, rng = u.path, headers.get("Range")
    viewer = cfg.viewer_dir
    if method != "GET":
        return json_response({"error": "only GET"}, 405)
    if path == "/api/places":
        return json_response(places(cfg))
    if path == "/api/ask":
        r = ask(cfg, q.get("place", ""), q.get("q", ""))
        return json_response(r.value) if isinstance(r, Ok) else json_response({"error": r.message}, 400)
    if path == "/api/changes":
        report = object_changes(cfg, q.get("place", ""))
        if report is None:
            return json_response({"error": "This place has no automatic count yet."}, 404)
        return json_response(report)
    if path in ("/", "/index.html"):
        return file_response(safe_join(viewer, "index.html"), rng)
    if m := re.fullmatch(r"/data/([a-z][a-z0-9_]*)/(.+)", path):
        return file_response(safe_join(cfg.work_root / m[1] / "viewer_data", m[2]), rng)
    if path.startswith(("/src/", "/node_modules/")) or path == "/style.css":
        return file_response(safe_join(viewer, path), rng)
    return json_response({"error": "not found"}, 404)


def make_handler(cfg: Config) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
            r = route(cfg, "GET", self.path, dict(self.headers))
            self.send_response(r.status)
            for k, v in r.headers:
                self.send_header(k, v)
            self.end_headers()
            try:
                if r.file is not None and r.span is not None:
                    with open(r.file, "rb") as fh:
                        fh.seek(r.span[0])
                        left = r.span[1] - r.span[0] + 1
                        while left > 0:
                            chunk = fh.read(min(1 << 20, left))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            left -= len(chunk)
                else:
                    self.wfile.write(r.body)
            except (BrokenPipeError, ConnectionResetError):
                pass                       # the browser cancelled (normal when a video seeks)

        def log_message(self, fmt: str, *args) -> None:
            if not self.path.startswith(("/node_modules/", "/data/")):
                super().log_message(fmt, *args)
    return Handler


def serve(cfg: Config, host: str = "127.0.0.1", port: int = 8152) -> None:
    print(f"Viewer: http://localhost:{port}/   (places: {[p['place'] for p in places(cfg)]})")
    ThreadingHTTPServer((host, port), make_handler(cfg)).serve_forever()
