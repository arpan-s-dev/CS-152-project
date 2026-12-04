"""Plain-English question -> a small request record for the Prolog memory search. Pure, pattern-based, testable.
The request is data (JSON), so the question text can never become Prolog code."""
from __future__ import annotations

import re

STOP = set("a an the of in on at to is was were did does do what which when where who show me find any all "
           "clip clips memory memories video videos with and or from for my our there it this that".split())
DATE = r"\d{4}-\d{2}-\d{2}(?:[t ]\d{2}:\d{2})?"          # a day, optionally with a time of day
REF = rf"(?:{DATE}|[a-z][a-z0-9_]*)"


def _thing(s: str) -> str:
    words = [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]
    return " ".join(words)


def parse_question(text: str) -> dict:
    q = " ".join(text.lower().strip().rstrip("?.!").split())
    rules = [
        (rf"(?:what|anything) changed between (?P<a>{REF}) and (?P<b>{REF})",
         lambda m: {"query": "changes", "from": m["a"], "to": m["b"]}),
        (rf"(?:compare|diff(?:erence)?)(?: between)? (?P<a>{REF}) (?:and|vs|with) (?P<b>{REF})",
         lambda m: {"query": "changes", "from": m["a"], "to": m["b"]}),
        (rf"(?:how did it look|what was (?:there|here)|show it|as of|on)\b.*?(?P<d>{DATE})",
         lambda m: {"query": "as_of", "date": m["d"]}),
        (r"when did (?P<t>.+?) (?:first )?(?:appear|show up|arrive|come)",
         lambda m: {"query": "first_seen", "thing": _thing(m["t"])}),
        (r"(?:first time|first) (?:i saw |we saw |seen )?(?P<t>.+)",
         lambda m: {"query": "first_seen", "thing": _thing(m["t"])}),
        (r"when (?:was|did i see|did we see) (?P<t>.+?) (?:last|last seen)",
         lambda m: {"query": "last_seen", "thing": _thing(m["t"])}),
        (r"(?:when did|where did) (?P<t>.+?) (?:disappear|go|leave|vanish)",
         lambda m: {"query": "history", "thing": _thing(m["t"])}),
        (r"(?:history of|what happened to|story of) (?P<t>.+)",
         lambda m: {"query": "history", "thing": _thing(m["t"])}),
        (r"^(?:what changed|timeline|changes|what is different|what's different)(?: over time)?$",
         lambda m: {"query": "timeline"}),
        (r"(?:clips|memories|videos|moments) (?:of|with) (?P<p>[a-z][a-z ]*)",
         lambda m: {"query": "person", "person": _thing(m["p"])}),
    ]
    for pattern, make in rules:
        m = re.search(pattern, q)
        if m:
            req = make(m)
            if req.get("thing", "x") and req.get("person", "x"):
                return req
    words = [w for w in re.findall(r"[a-z0-9]+", q) if w not in STOP]
    return {"query": "search", "words": words} if words else {"query": "timeline"}
