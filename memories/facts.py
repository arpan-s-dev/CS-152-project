"""Manifest -> Prolog facts (a pure text transformation). The rules that reason over them are in ../prolog/."""
from __future__ import annotations

from datetime import datetime

from .model import Manifest


def atom(s: str) -> str:
    """Always quote: safe for any id, even ones that look like variables or keywords."""
    return "'" + s.replace("\\", "\\\\").replace("'", "\\'") + "'"


def string(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def when(t: datetime) -> str:
    """date(Y,M,D,H,Min): one arity for every visit, so the standard order of terms sorts them by time."""
    return f"date({t.year},{t.month},{t.day},{t.hour},{t.minute})"


def facts_for(m: Manifest) -> str:
    lines = [f"place({atom(m.place)}, {string(m.title)})."]
    lines += [f"capture({atom(c.id)}, {atom(m.place)}, {when(c.when)})." for c in m.captures]
    lines += [f"seen({atom(c.id)}, {atom(o)})." for c in m.captures for o in c.objects]
    lines += [f"clip({atom(c.id)}, {atom(c.capture)}, {c.start}, {c.end if c.end is not None else -1}, "
              f"{string(c.title)})." for c in m.clips]
    lines += [f"clip_tag({atom(c.id)}, {atom(t)})." for c in m.clips for t in c.tags]
    lines += [f"clip_person({atom(c.id)}, {atom(p)})." for c in m.clips for p in c.people]
    header = [f"% Generated from the {m.place} manifest - do not edit by hand.",
              ":- discontiguous place/2, capture/3, seen/2, clip/5, clip_tag/2, clip_person/2."]
    return "\n".join(header + lines) + "\n"
