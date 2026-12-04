#!/usr/bin/env bash
# Place December through the Room Scout walk, which already sits in the November room.
# December-to-November links are parked for this run and put back afterwards.
set -euo pipefail
P=/mnt/c/Users/ranji/152
W=/root/cs152/work/student_lounge
LOG=$HOME/cs152/work/_exp/dec_via_scout.log
exec >> "$LOG" 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }

say "listing the December pictures"
python3 - << 'PY'
from pathlib import Path
import sqlite3
src = Path("/root/cs152/work/student_lounge/colmap/dec_reg_txt/images.txt")
names = []
check = {}
pending = False
for line in src.open():
    if pending:
        pending = False
        continue
    parts = line.split()
    if len(parts) == 10 and parts[-1].endswith(".jpg"):
        name = parts[-1]
        if name.startswith(("d04_", "d05_", "d06_")):
            names.append(name)
        elif name[:4] in ("s0m_", "s0w_", "d00_") and name[:4] not in check:
            check[name[:4]] = (int(parts[0]), name)
        pending = True
Path("/tmp/dec_names.txt").write_text("\n".join(names) + "\n")
print(f"december pictures {len(names)}")
if "s0m_" not in check or "d00_" not in check:
    raise SystemExit("the model is missing a scout picture or a November picture")
con = sqlite3.connect("/root/cs152/work/student_lounge/colmap/database.db")
ids = dict(con.execute("SELECT name, image_id FROM images"))
for pre, (mid, name) in check.items():
    print(pre, "model", mid, "db", ids.get(name))
    if ids.get(name) != mid:
        raise SystemExit(f"{name} id differs, not placing December")
PY

say "keeping November and the Room Scout walk"
rm -rf "$W/colmap/dec_ref"
mkdir -p "$W/colmap/dec_ref"
colmap image_deleter --input_path "$W/colmap/dec_reg" --output_path "$W/colmap/dec_ref" \
  --image_names_path /tmp/dec_names.txt

say "parking December-to-November links"
python3 "$P/scout/park_dec_links.py" hide
restore() { python3 "$P/scout/park_dec_links.py" restore || true; }
trap restore EXIT

say "placing December onto the Room Scout walk"
rm -rf "$W/colmap/dec_via_scout"
mkdir -p "$W/colmap/dec_via_scout"
REG=(--Mapper.ba_refine_focal_length 0 --Mapper.ba_refine_extra_params 0 --Mapper.ba_refine_principal_point 0)
if colmap image_registrator -h 2>&1 | grep -q fix_existing_images; then
  REG+=(--Mapper.fix_existing_images 1)
fi
colmap image_registrator --database_path "$W/colmap/database.db" --input_path "$W/colmap/dec_ref" \
  --output_path "$W/colmap/dec_via_scout" "${REG[@]}" > "$W/logs/register_dec_scout.log" 2>&1
rm -rf "$W/colmap/dec_via_scout_txt"
mkdir -p "$W/colmap/dec_via_scout_txt"
colmap model_converter --input_path "$W/colmap/dec_via_scout" \
  --output_path "$W/colmap/dec_via_scout_txt" --output_type TXT
python3 "$P/scout/place_december_only.py"
say "December is in the November room"
