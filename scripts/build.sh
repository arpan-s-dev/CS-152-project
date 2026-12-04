#!/usr/bin/env bash
# Run the pipeline from WSL with the project's venv.   Usage: scripts/build.sh places/kitchen/manifest.json [--until STAGE]
cd "$(dirname "$0")/.." || exit 1
source ~/cs152/app-venv/bin/activate
exec python -u -m memories build "$@"
