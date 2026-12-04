"""The imperative shell: everything that touches processes, files, the GPU tools or the database lives here.
Each function is small and returns a Result (or a lazy iterator), so the functional core never sees an exception."""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
from PIL import Image

from .fp import Err, Ok, Result


def tail(path: Path, n: int = 8) -> str:
    try:
        return " | ".join(path.read_text(errors="replace").replace("\r", "\n").splitlines()[-n:])
    except OSError:
        return "(no log)"


def run(cmd: Sequence[str | os.PathLike], log: Path, stage: str, cwd: Path | None = None,
        env: dict[str, str] | None = None) -> Result[Path]:
    """Run a command, sending all output to a log file. Non-zero exit -> Err with the log's last lines."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as fh:
        fh.write("$ " + " ".join(map(str, cmd)) + "\n")
        fh.flush()
        try:
            p = subprocess.run(list(map(str, cmd)), cwd=cwd, stdout=fh, stderr=subprocess.STDOUT,
                               env={**os.environ, **(env or {})})
        except OSError as e:
            return Err(stage, f"could not start {cmd[0]}: {e}")
    return Ok(log) if p.returncode == 0 else Err(stage, f"{Path(str(cmd[0])).name} exited {p.returncode}: {tail(log)}")


def last_line(log: Path) -> str:
    return (log.read_text(errors="replace").strip().splitlines() or [""])[-1]


def probe(ffprobe: str, video: str) -> Result[dict]:
    try:
        out = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", video],
                             capture_output=True, text=True, check=True).stdout
        streams = json.loads(out).get("streams", [])
        return Ok(streams[0]) if streams else Err("probe", f"no video stream in {video}")
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as e:
        return Err("probe", f"{video}: {e}")


def raw_frames(ffmpeg: str, video: str, w: int, h: int, gray: bool) -> Iterator[np.ndarray]:
    """Lazily decode a video into numpy frames (phone rotation applied, scaled to w x h). One frame in memory."""
    ch = 1 if gray else 3
    p = subprocess.Popen([ffmpeg, "-v", "error", "-i", video, "-an", "-fps_mode", "passthrough",
                          "-vf", f"scale={w}:{h}:flags=area", "-pix_fmt", "gray" if gray else "rgb24",
                          "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    size = w * h * ch
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape((h, w) if gray else (h, w, 3))
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


def save_jpeg(img: np.ndarray, path: Path, quality: int = 95) -> None:
    Image.fromarray(img).save(path, quality=quality)


def write_atomic(path: Path, data: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data.encode() if isinstance(data, str) else data)
    tmp.replace(path)
    return path


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return default


def db_images(db: Path) -> list[tuple[int, str, int]]:
    with sqlite3.connect(db) as c:
        return c.execute("SELECT image_id, name, camera_id FROM images ORDER BY name").fetchall()


def db_set_simple_radial(db: Path, camera_id: int, w: int, h: int, f: float) -> None:
    """Make the database camera match the starting model camera (SIMPLE_RADIAL = model 2: f, cx, cy, k)."""
    with sqlite3.connect(db) as c:
        c.execute("UPDATE cameras SET model=2, width=?, height=?, params=?, prior_focal_length=1 WHERE camera_id=?",
                  (w, h, np.array([f, w / 2, h / 2, 0.0], np.float64).tobytes(), camera_id))


def link_tree(names: Sequence[str], src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for n in names:
        target = dst / n
        if not target.exists():
            target.symlink_to(src / n)
