"""Command line.
  python -m memories build places/kitchen/manifest.json [--until fast] [--config cfg.json]
  python -m memories ask kitchen "when did the black wok first appear?"
  python -m memories serve [--port 8152]
"""
from __future__ import annotations

import argparse
import json
import sys

from .config import load_config
from .fp import Err, Ok, bind


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="memories")
    ap.add_argument("--config", help="JSON file overriding config defaults")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="run the pipeline for one place")
    b.add_argument("manifest")
    from .pipeline import NAMES
    b.add_argument("--until", choices=NAMES, default="export")
    a = sub.add_parser("ask", help="ask the memory search a question")
    a.add_argument("place")
    a.add_argument("question")
    s = sub.add_parser("serve", help="serve the viewer and the search API")
    s.add_argument("--port", type=int, default=8152)
    s.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)

    if args.cmd == "build":
        from .model import load_manifest
        from .pipeline import build_place
        out = bind(load_manifest(args.manifest), lambda m: build_place(m, cfg, args.until))
    elif args.cmd == "ask":
        from .search import ask
        out = ask(cfg, args.place, args.question)
        if isinstance(out, Ok):
            print(json.dumps(out.value, indent=1))
    else:
        from .server import serve
        serve(cfg, args.host, args.port)
        return 0
    if isinstance(out, Err):
        print(f"FAILED in stage '{out.stage}': {out.message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
