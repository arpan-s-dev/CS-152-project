#!/usr/bin/env bash
# Regenerate only the Prolog facts for a place (cheap; the full build does this too).  Usage: scripts/facts.sh places/kitchen/manifest.json
cd "$(dirname "$0")/.." || exit 1
source ~/cs152/app-venv/bin/activate
python - "$1" <<'EOF'
import sys
from memories.config import load_config
from memories.facts import facts_for
from memories.model import load_manifest
from memories.search import facts_path
r = load_manifest(sys.argv[1])
if not hasattr(r, "value"):
    sys.exit(f"manifest error: {r.message}")
p = facts_path(load_config(), r.value.place)
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(facts_for(r.value))
print("wrote", p)
EOF
