#!/usr/bin/env bash
# Start the backend (viewer + data + memory search) from WSL.  Open http://localhost:8152/ in a browser.
# OPEN_BROWSER=1 also opens the viewer in the Windows default browser once the server answers (used by demo.cmd).
cd "$(dirname "$0")/.." || exit 1
source ~/cs152/app-venv/bin/activate
port="${1:-8152}"
if [ "${OPEN_BROWSER:-0}" = 1 ]; then
  (
    for _ in $(seq 60); do
      if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
        "${OPEN_CMD:-explorer.exe}" "http://localhost:$port/"
        exit 0
      fi
      sleep 0.5
    done
  ) &
fi
exec python -u -m memories serve --port "$port"
