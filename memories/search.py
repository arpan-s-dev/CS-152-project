"""Bridge to the Prolog memory search: question -> request (pure) -> swipl (effect) -> answer (data)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .config import Config
from .fp import Err, Ok, Result, fmap
from .questions import parse_question


def facts_path(cfg: Config, place: str) -> Path:
    return cfg.work_root / place / "viewer_data" / "facts.pl"


def run_prolog(cfg: Config, facts: Path, request: dict) -> Result[dict]:
    if not facts.exists():
        return Err("search", f"no facts for this place yet ({facts})")
    try:
        p = subprocess.run([cfg.swipl, str(cfg.prolog_dir / "api.pl"), "--", str(facts)], input=json.dumps(request),
                           capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as e:
        return Err("search", f"prolog did not run: {e}")
    try:
        ans = json.loads(p.stdout)
    except json.JSONDecodeError:
        return Err("search", f"prolog exited {p.returncode}: {p.stderr.strip()[-400:]}")
    return Err("search", ans["error"]) if "error" in ans else Ok(ans)


def ask(cfg: Config, place: str, question: str) -> Result[dict]:
    request = parse_question(question)
    return fmap(run_prolog(cfg, facts_path(cfg, place), request),
                lambda ans: {"question": question, "request": request, "answer": ans})
