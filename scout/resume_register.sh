#!/usr/bin/env bash
# The matches are already saved. Restore the November features that were overwritten,
# match only those pictures again, then place the new pictures into the November model.
set -euo pipefail
P=/mnt/c/Users/ranji/152
W=/root/cs152/work/student_lounge
GS=$HOME/cs152/third_party/gsplat-v150
LOG=$HOME/cs152/work/_exp/one_lounge.log
exec >> "$LOG" 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }

say "restoring the November features"
python3 "$P/scout/restore_nov_features.py"

say "matching the restored pictures"
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
source "$GS/.venv/bin/activate"
cd "$GS"
python -u "$P/scout/rematch_changed.py"

say "verifying the new pairs"
colmap matches_importer --database_path "$W/colmap/database.db" \
  --match_list_path "$W/colmap/pairs_changed.txt" --match_type pairs \
  --SiftMatching.use_gpu 0 --TwoViewGeometry.max_num_trials 3000 \
  > "$W/logs/verify_changed.log" 2>&1
say "matches verified"

say "placing the new pictures into the November model"
rm -rf "$W/colmap/dec_reg"
mkdir -p "$W/colmap/dec_reg"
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
