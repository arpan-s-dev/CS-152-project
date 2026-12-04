"""The whole pipeline is one fold over a list of named stages:  manifest -> keyframes -> fast model -> accurate model
-> viewer files. Every stage is Build -> Result[Build], so the first failure stops the fold and is reported as data."""
from __future__ import annotations

from typing import Callable

from . import stages as s
from .config import Config
from .fp import Result, run_steps
from .model import Manifest

STAGES: tuple[tuple[str, Callable[[s.Build], Result[s.Build]]], ...] = (
    ("extract", s.extract),     # sharpest frame per time window, all dates          (functional: lazy streams)
    ("fast", s.fast),           # DA3-Streaming: one shared 3D space in minutes        (the "live" model)
    ("preview", s.preview),     # viewer can already show point clouds per date
    ("match", s.match),         # COLMAP features, pairs chosen from the shared poses (incl. across dates)
    ("refine", s.refine),       # bundle adjustment of all dates together             (the accurate model, part 1)
    ("split", s.split),         # one scene per date, same space
    ("train", s.train),         # one Gaussian splat per date                         (the accurate model, part 2)
    ("anchor", s.anchor),       # separately filmed clips: register their frames into the shared space
    ("export", s.export),       # .splat files, clip videos, scene.json, Prolog facts
)
NAMES = tuple(n for n, _ in STAGES)


def build_place(m: Manifest, cfg: Config, until: str = "export", log: Callable[[str], None] = print
                ) -> Result[s.Build]:
    chosen = STAGES[: NAMES.index(until) + 1]
    return run_steps(chosen, s.Build(manifest=m, cfg=cfg, log=log), log)
