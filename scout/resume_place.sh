#!/usr/bin/env bash
# Continue after the crash. The matches are already in the database. The text model is ready.
# Convert it to the binary folder the registrator reads, then place the new pictures.
set -euo pipefail
P=/mnt/c/Users/ranji/152
W=/root/cs152/work/student_lounge
GS=$HOME/cs152/third_party/gsplat-v150
LOG=$HOME/cs152/work/_exp/one_lounge.log
exec >> "$LOG" 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }
say "converting the November model"
rm -rf "$W/colmap/nov_bin" "$W/colmap/dec_reg"
mkdir -p "$W/colmap/nov_bin" "$W/colmap/dec_reg"
colmap model_converter --input_path "$W/colmap/nov_ids" --output_path "$W/colmap/nov_bin" --output_type BIN
ls -lh "$W/colmap/nov_bin"
say "placing the new pictures into the November model"
REG=(--Mapper.ba_refine_focal_length 0 --Mapper.ba_refine_extra_params 0 --Mapper.ba_refine_principal_point 0)
if colmap image_registrator -h 2>&1 | grep -q fix_existing_images; then
  REG+=(--Mapper.fix_existing_images 1)
fi
colmap image_registrator --database_path "$W/colmap/database.db" --input_path "$W/colmap/nov_bin" \
  --output_path "$W/colmap/dec_reg" "${REG[@]}" > "$W/logs/register_one.log" 2>&1
rm -rf "$W/colmap/dec_reg_txt"
mkdir -p "$W/colmap/dec_reg_txt"
colmap model_converter --input_path "$W/colmap/dec_reg" --output_path "$W/colmap/dec_reg_txt" --output_type TXT
python3 "$P/scout/add_december.py" movement /tmp/nov_txt "$W/colmap/dec_reg_txt"
say "the November cameras stayed put"
python3 "$P/scout/place_on_timeline.py"
say "the renders share one room"
