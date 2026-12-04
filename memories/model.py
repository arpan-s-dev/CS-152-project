"""Immutable records for one place: its captures (one video per visit) and its memory clips. Parsing is pure."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .fp import Err, Ok, Result, attempt, bind

ID = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class Walk:
    """One video of a visit. Most visits have one; a visit can have several (e.g. one route filmed with two lenses).
    All walks of a visit train one splat, and each walk gets its own lens (camera) in the refinement."""
    id: str                          # "" for the only video of a visit
    video: str                       # absolute path
    focal: float | None = None       # known focal length as a fraction of the frame's long side (None = unknown)


@dataclass(frozen=True)
class Capture:
    id: str
    when: datetime                   # date, and time of day when known (several visits can be on one day)
    walks: tuple[Walk, ...]
    note: str = ""
    objects: tuple[str, ...] = ()    # things visible on that visit (hand annotations or a detector later)

    @property
    def video(self) -> str:          # the visit's first (often only) video
        return self.walks[0].video

    def walk(self, wid: str) -> Walk:
        return next(w for w in self.walks if w.id == wid)


@dataclass(frozen=True)
class Clip:
    """A memory clip. Either a segment of a capture's walk-through video (video=None), or its own video file filmed
    on that visit (video=path), which the pipeline places in 3D by matching its frames against the room."""
    id: str
    capture: str
    start: float                     # seconds into the video
    end: float | None                # None = to the end of the clip's own video
    title: str
    people: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    video: str | None = None
    walk: str = ""                   # which of the visit's walks start/end refer to


@dataclass(frozen=True)
class Manifest:
    place: str
    title: str
    target_fps: float
    captures: tuple[Capture, ...]    # sorted by time
    clips: tuple[Clip, ...]
    poses: str = "da3"               # how cameras are found: "da3" (fast poses, refined) or "sfm" (from matches)
    splat_steps: int | None = None   # training steps for this place (None = the default)

    def capture(self, cid: str) -> Capture:
        return next(c for c in self.captures if c.id == cid)


def stamp(t: datetime) -> str:
    """'2026-11-18' for a date-only visit, '2026-11-18T17:08' when the time of day is known."""
    return t.strftime("%Y-%m-%d") if (t.hour, t.minute) == (0, 0) else t.strftime("%Y-%m-%dT%H:%M")


def _thing(s: str) -> str:
    """'Black wok' -> 'black_wok' (one Prolog-friendly atom per thing)."""
    return re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")


def _problems(m: Manifest) -> list[str]:
    ids = [c.id for c in m.captures] + [c.id for c in m.clips]
    cap_ids = {c.id for c in m.captures}
    walk_ids = {c.id: {w.id for w in c.walks} for c in m.captures}
    whens = [c.when for c in m.captures]
    return ([f"bad id '{i}' (use lowercase letters, digits, _)" for i in ids if not ID.match(i)]
            + [f"duplicate id '{i}'" for i in sorted({i for i in ids if ids.count(i) > 1})]
            + [f"two captures at the same time {stamp(w)} (add the time of day)"
               for w in sorted({w for w in whens if whens.count(w) > 1})]
            + [f"clip '{c.id}' points to unknown capture '{c.capture}'" for c in m.clips if c.capture not in cap_ids]
            + [f"capture '{c.id}' has no video" for c in m.captures if not c.walks]
            + [f"capture '{c.id}': give each of its videos a different id (lowercase letters, digits, _)"
               for c in m.captures if len(c.walks) > 1
               and (len(walk_ids[c.id]) < len(c.walks) or not all(ID.match(w.id) for w in c.walks))]
            + [f"clip '{c.id}' points to unknown walk '{c.walk}' of '{c.capture}'" for c in m.clips
               if c.walk and c.walk not in walk_ids.get(c.capture, set())]
            + [f"clip '{c.id}' ends before it starts" for c in m.clips
               if c.start < 0 or (c.end is not None and not c.end > c.start)]
            + [f"clip '{c.id}' needs an end time (or its own video)" for c in m.clips if c.end is None and not c.video]
            + ([] if m.captures else ["no captures"])
            + ([] if m.poses in ("da3", "sfm") else [f"poses must be 'da3' or 'sfm', not '{m.poses}'"])
            + ([] if m.target_fps > 0 else ["target_fps must be > 0"])
            + ([] if ID.match(m.place) else [f"bad place id '{m.place}'"]))


def parse_manifest(d: dict[str, Any], root: Path) -> Result[Manifest]:
    """dict (from JSON) -> validated Manifest. Relative video paths are resolved against `root`.
    A capture's time is "when" (or "date"): "2026-11-18" or "2026-11-18T17:08".
    A capture has one "video", or several "videos": [{"id": "wide", "video": ..., "focal": 0.49}, ...]."""
    path = lambda p: str((root / p).resolve())
    focal = lambda w: float(w["focal"]) if w.get("focal") else None

    def walks(c: dict[str, Any]) -> tuple[Walk, ...]:
        if "videos" in c:
            return tuple(Walk(w["id"], path(w["video"]), focal(w)) for w in c["videos"])
        return (Walk("", path(c["video"]), focal(c)),)

    def build(d: dict[str, Any]) -> Manifest:
        caps = tuple(sorted((Capture(id=c["id"], when=datetime.fromisoformat(c.get("when") or c["date"]),
                                     walks=walks(c), note=c.get("note", ""),
                                     objects=tuple(_thing(o) for o in c.get("objects", ())))
                             for c in d["captures"]), key=lambda c: (c.when, c.id)))
        first = {c.id: c.walks[0].id for c in caps if c.walks}       # a clip without "walk" refers to the first one
        clips = tuple(Clip(id=c["id"], capture=c["capture"], start=float(c.get("start", 0)),
                           end=float(c["end"]) if c.get("end") is not None else None,
                           title=c["title"], people=tuple(_thing(p) for p in c.get("people", ())),
                           tags=tuple(_thing(t) for t in c.get("tags", ())),
                           video=path(c["video"]) if c.get("video") else None, walk=c.get("walk") or first.get(c["capture"], ""))
                      for c in d.get("clips", ()))
        return Manifest(place=d["place"], title=d.get("title", d["place"]),
                        target_fps=float(d.get("target_fps", 5)), captures=caps, clips=clips,
                        poses=d.get("poses", "da3"),
                        splat_steps=int(d["splat_steps"]) if d.get("splat_steps") else None)

    def validate(m: Manifest) -> Result[Manifest]:
        p = _problems(m)
        return Err("manifest", "; ".join(p)) if p else Ok(m)

    return bind(attempt("manifest", build)(d), validate)


def load_manifest(path: str | Path) -> Result[Manifest]:
    path = Path(path).resolve()
    return bind(attempt("manifest", lambda p: json.loads(p.read_text(encoding="utf-8")))(path),
                lambda d: parse_manifest(d, path.parent))
