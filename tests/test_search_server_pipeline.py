"""Tests for the question parser, Prolog bridge, backend routing, memoised stages and the OOP contrast."""
from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from contrast.keyframes_oop import KeyframeSelector, select_imperative
from memories.config import Config
from memories.facts import facts_for
from memories.fp import Err, Ok
from memories.frames import pick_sharpest
from memories.model import parse_manifest
from memories.questions import parse_question
from memories.search import run_prolog
from memories.server import parse_range, route, safe_join
from memories.stages import Build, memoised, paths

MANIFEST = {"place": "room", "captures": [
    {"id": "a", "date": "2026-01-10", "video": "a.mp4", "objects": ["sofa", "black wok"]},
    {"id": "b", "date": "2026-02-01", "video": "b.mp4", "objects": ["sofa", "grey wok"]},
    {"id": "c", "date": "2026-03-05", "video": "c.mp4", "objects": ["black wok"]}],
    "clips": [{"id": "k1", "capture": "a", "start": 0, "end": 4, "title": "Dinner with Alex", "people": ["alex"],
               "tags": ["black wok"]},
              {"id": "k2", "capture": "c", "start": 1, "end": 3, "title": "Alex cooking again", "people": ["alex"]}]}


@pytest.fixture
def manifest():
    return parse_manifest(MANIFEST, Path("/x")).value


# ---------- questions -> requests -----------------------------------------------------------------------------------
@pytest.mark.parametrize("q, req", [
    ("When did the wok first appear?", {"query": "first_seen", "thing": "wok"}),
    ("what changed between v2 and v4", {"query": "changes", "from": "v2", "to": "v4"}),
    ("What changed between 2026-01-01 and 2026-03-01?", {"query": "changes", "from": "2026-01-01", "to": "2026-03-01"}),
    ("how did it look on 2026-02-14", {"query": "as_of", "date": "2026-02-14"}),
    ("how did it look on 2026-11-18 18:00", {"query": "as_of", "date": "2026-11-18 18:00"}),
    ("what happened to the black wok", {"query": "history", "thing": "black wok"}),
    ("clips with Alex", {"query": "person", "person": "alex"}),
    ("what changed?", {"query": "timeline"}),
    ("birthday cake", {"query": "search", "words": ["birthday", "cake"]}),
    ("", {"query": "timeline"}),
])
def test_parse_question(q, req):
    assert parse_question(q) == req


@given(st.text(max_size=200))
def test_parse_question_never_crashes_and_always_gives_a_known_query(text):
    assert parse_question(text)["query"] in {"search", "person", "first_seen", "last_seen", "history", "timeline",
                                             "changes", "as_of"}


# ---------- facts + Prolog -----------------------------------------------------------------------------------------
def test_facts_quote_everything(manifest):
    text = facts_for(manifest)
    assert "capture('a', 'room', date(2026,1,10,0,0))." in text and "seen('a', 'black_wok')." in text
    evil = replace(manifest, title='x"). halt. ("')
    assert 'halt' in facts_for(evil) and '\\"). halt.' in facts_for(evil)


needs_swipl = pytest.mark.skipif(shutil.which("swipl") is None, reason="SWI-Prolog not installed")


@needs_swipl
def test_prolog_answers_through_the_bridge(manifest, tmp_path):
    facts = tmp_path / "facts.pl"
    facts.write_text(facts_for(manifest))
    cfg = Config()
    ask = lambda q: run_prolog(cfg, facts, parse_question(q))
    first = ask("when did the wok first appear").value
    assert [(e["thing"], e["capture"]) for e in first["events"]] == [("black_wok", "a"), ("grey_wok", "b")]
    assert [c["id"] for c in ask("clips with alex").value["clips"]] == ["k1", "k2"]
    diff = ask("what changed between a and c").value
    assert diff["added"] == [] and sorted(diff["removed"]) == ["sofa"]
    assert ask("how did it look on 2026-02-20").value["capture"] == "b"
    assert isinstance(run_prolog(cfg, tmp_path / "missing.pl", {"query": "timeline"}), Err)


@needs_swipl
def test_prolog_orders_same_day_visits_by_time(tmp_path):
    m = parse_manifest({"place": "lounge", "captures": [
        {"id": "c", "when": "2026-11-18T21:20", "video": "c", "objects": ["laptop on table"]},
        {"id": "a", "when": "2026-11-18T17:08", "video": "a", "objects": ["person at desk"]},
        {"id": "b", "when": "2026-11-18T17:19", "video": "b"}]}, Path("/x")).value
    facts = tmp_path / "facts.pl"
    facts.write_text(facts_for(m))
    ask = lambda q: run_prolog(Config(), facts, parse_question(q)).value
    events = ask("what changed")["events"]
    assert [(e["capture"], e["date"], e["thing"], e["change"]) for e in events] == [
        ("b", "2026-11-18T17:19", "person_at_desk", "disappeared"),
        ("c", "2026-11-18T21:20", "laptop_on_table", "appeared")]
    assert ask("how did it look on 2026-11-18 18:00")["capture"] == "b"
    assert ask("how did it look on 2026-11-18")["capture"] == "c"          # a whole day = its end
    assert ask("what changed between a and c")["added"] == ["laptop_on_table"]


# ---------- backend --------------------------------------------------------------------------------------------------
def test_safe_join_blocks_path_traversal(tmp_path):
    (tmp_path / "ok.txt").write_text("hi")
    (tmp_path.parent / "secret.txt").write_text("no")
    assert safe_join(tmp_path, "ok.txt") == (tmp_path / "ok.txt").resolve()
    assert safe_join(tmp_path, "../secret.txt") is None
    assert safe_join(tmp_path, "%2e%2e/secret.txt") is None
    assert safe_join(tmp_path, "nope.txt") is None


@pytest.mark.parametrize("h, span", [("bytes=0-9", (0, 9)), ("bytes=90-", (90, 99)), ("bytes=-10", (90, 99)),
                                     ("bytes=50-500", (50, 99)), ("bytes=200-300", None), ("junk", None), (None, None)])
def test_parse_range(h, span):
    assert parse_range(h, 100) == span


def test_routes(tmp_path):
    viewer = tmp_path / "viewer"
    (viewer / "src").mkdir(parents=True)
    (viewer / "index.html").write_text("<html>")
    (viewer / "src" / "main.js").write_text("x")
    data = tmp_path / "work" / "room" / "viewer_data"
    data.mkdir(parents=True)
    (data / "scene.json").write_text(json.dumps({"place": "room", "title": "R", "dates": [{"splat": "s"}], "clips": []}))
    cfg = replace(Config(), viewer_dir=viewer, work_root=tmp_path / "work")
    assert route(cfg, "GET", "/", {}).file.name == "index.html"
    assert route(cfg, "GET", "/src/main.js", {}).status == 200
    assert route(cfg, "GET", "/data/room/scene.json", {"Range": "bytes=0-1"}).status == 206
    assert route(cfg, "GET", "/data/room/../../secret", {}).status == 404
    assert route(cfg, "GET", "/data/Bad/scene.json", {}).status == 404
    assert json.loads(route(cfg, "GET", "/api/places", {}).body) == [
        {"place": "room", "title": "R", "dates": 1, "clips": 0, "splats": 1, "first": None, "last": None,
         "visits": [None], "frames": 0, "psnr": None, "thumb": None}]
    assert route(cfg, "POST", "/api/places", {}).status == 405
    assert json.loads(route(cfg, "GET", "/api/changes?place=room", {}).body)["error"].startswith("This place")
    counted = tmp_path / "work" / "room" / "objects" / "timeline" / "result"
    counted.mkdir(parents=True)
    (counted / "objects.json").write_text(json.dumps({
        "counts": {"v1": {"chair": 1}},
        "differences": [{"before": "v1", "after": "v3", "events": [{"kind": "appeared", "label": "sofa"}]}],
    }))
    body = json.loads(route(cfg, "GET", "/api/changes?place=room", {}).body)
    assert body["steps"] == [{"before": "v1", "after": "v3", "lines": ["1 sofa appeared"]}]
    assert route(cfg, "GET", "/api/changes?place=../room", {}).status == 404


# ---------- memoised stages -------------------------------------------------------------------------------------------
def test_stage_runs_once_then_is_cached_and_reruns_when_inputs_change(manifest, tmp_path):
    calls = []
    body = lambda b: (calls.append(b.fp), Ok(b))[1]
    b = Build(manifest=manifest, cfg=replace(Config(), work_root=tmp_path), log=lambda s: None)
    paths(b).stamps.mkdir(parents=True)
    stage = memoised("demo", lambda b: b.cfg.splat_steps, body)
    first = stage(b).value
    again = stage(b).value
    assert len(calls) == 1 and first.fp == again.fp                     # second run skipped
    stage(replace(b, cfg=replace(b.cfg, splat_steps=10))).value          # a changed input re-runs
    stage(replace(b, fp="upstream changed")).value                      # so does any upstream change
    assert len(calls) == 3
    failing = memoised("bad", lambda b: 0, lambda b: Err("bad", "no"))
    assert isinstance(failing(b), Err) and isinstance(failing(b), Err)   # failures are never cached


# ---------- CLO 8 contrast: the OOP version has a shared-state bug the functional version cannot have --------------
def oop_select(scores, src=30.0, tgt=5.0):
    sel = KeyframeSelector(src, tgt)
    for i, s in enumerate(scores):
        sel.feed(i, s)
    return list(sel.finish())


@given(st.lists(st.floats(0, 100, allow_nan=False), max_size=120))
def test_imperative_and_functional_agree_on_one_video(scores):
    assert select_imperative(scores, 30.0, 5.0) == list(pick_sharpest(enumerate(scores), 30.0, 5.0))


def test_oop_selector_leaks_state_between_videos():
    video1, video2 = [1.0, 9.0, 2.0] * 4, [5.0, 1.0, 0.0] * 4
    fresh2 = list(pick_sharpest(enumerate(video2), 30.0, 5.0))
    oop_select(video1)
    leaked = oop_select(video2)
    assert leaked != fresh2 and leaked[-len(fresh2):] == fresh2           # video 1's frames are still in there
    assert list(pick_sharpest(enumerate(video2), 30.0, 5.0)) == fresh2    # the pure version: same answer every time
