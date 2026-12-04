"""Where the tools live and the knobs of the pipeline - one frozen record, overridable from a JSON file or env."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields, replace
from pathlib import Path

HOME = Path.home()
PROJECT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    work_root: Path = HOME / "cs152" / "work"                       # big generated data (keep on the Linux disk)
    da3_dir: Path = HOME / "cs152" / "third_party" / "Depth-Anything-3"
    da3_config: str = "configs/cs152_8gb.yaml"                      # DA3-BASE, chunk 60, overlap 30 (fits 8 GB)
    gsplat_dir: Path = HOME / "cs152" / "third_party" / "gsplat-v150"
    cuda_home: Path = Path("/usr/local/cuda-12.8")
    colmap: str = "colmap"
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    swipl: str = "swipl"
    frame_long_side: int = 1920        # keyframes are stored at most this big
    score_width: int = 270             # sharpness is measured on a small grey copy (fast)
    threads: int = 8
    sift_peak: float = 0.004           # poses "sfm": a lower contrast threshold finds features on plain walls
    sift_features: int = 6000          # poses "sfm": at most this many per frame (more is slower, not better)
    ba_rounds: int = 5                 # triangulate + bundle-adjust rounds
    splat_steps: int = 7000
    data_factor: int = 2               # train splats at half resolution (better on 8 GB, and sharper here)
    pose_opt: bool = True
    clip_height: int = 960             # clip videos are re-encoded to this height
    prolog_dir: Path = PROJECT / "prolog"
    viewer_dir: Path = PROJECT / "viewer"

    @property
    def da3_python(self) -> Path:
        return self.da3_dir / ".venv" / "bin" / "python"

    @property
    def gsplat_python(self) -> Path:
        return self.gsplat_dir / ".venv" / "bin" / "python"


def load_config(path: str | None = None) -> Config:
    """Defaults <- optional JSON file <- MEMORIES_<FIELD> environment variables."""
    data = json.loads(Path(path).read_text()) if path else {}
    data |= {f.name: os.environ[f"MEMORIES_{f.name.upper()}"] for f in fields(Config)
             if f"MEMORIES_{f.name.upper()}" in os.environ}
    types = {f.name: f.type for f in fields(Config)}

    def coerce(k: str, v: object) -> object:
        t = types[k]
        return (Path(v) if t == "Path" else int(v) if t == "int" else float(v) if t == "float" else
                (str(v).lower() in ("1", "true", "yes")) if t == "bool" else v)
    return replace(Config(), **{k: coerce(k, v) for k, v in data.items() if k in types})
