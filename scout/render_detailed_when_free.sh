#!/usr/bin/env bash
# Finish the detailed 1896-frame lounge video once the graphics card is free.
# The command line includes fly_one.py so the join keeps waiting until this exits.
set -euo pipefail
P=/mnt/c/Users/ranji/152
LOG=$HOME/cs152/work/_exp/detailed_lapse.log
mkdir -p "$HOME/cs152/work/_exp"
exec >> "$LOG" 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }
say "waiting for Room 326 to leave the graphics card"
while pgrep -f "examples/simple_trainer.py" >/dev/null; do sleep 20; done
say "rendering the detailed 1896-frame lounge"
bash "$P/scout/render_scout_timelapse.sh"
if [ ! -f "$P/captures/student_lounge_november.mp4" ]; then
  cp -f "$P/captures/student_lounge_3d.mp4" "$P/captures/student_lounge_november.mp4" || true
fi
cp -f "$P/captures/lounge_scout_3d.mp4" "$P/captures/student_lounge_3d.mp4"
say "detailed time lapse is captures/lounge_scout_3d.mp4 and captures/student_lounge_3d.mp4"
touch /tmp/scout_lapse_done
