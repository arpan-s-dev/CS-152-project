#!/usr/bin/env bash
# One student lounge. Register the Room Scout walk and the December walks into the
# November model, move those finished renders into that same room, then render one time lapse.
set -euo pipefail
P=/mnt/c/Users/ranji/152
W=/root/cs152/work/student_lounge
LOG=$HOME/cs152/work/_exp/one_lounge.log
GS=$HOME/cs152/third_party/gsplat-v150
mkdir -p "$HOME/cs152/work/_exp" "$W/logs" "$W/colmap"
exec >> "$LOG" 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }

say "linking the Room Scout pictures next to the November frames"
python3 - << 'PY'
import os
from pathlib import Path
src = Path("/root/cs152/work/lounge_scout/scene/images")
dst = Path("/root/cs152/work/student_lounge/frames")
n = 0
for f in src.glob("*.jpg"):
    target = dst / f.name
    if not target.exists():
        os.link(f, target)
    n += 1
print(f"scout pictures ready: {n}")
PY

say "features for the two lenses"
source "$HOME/cs152/app-venv/bin/activate"
feat() {
  pre="$1"
  params="$2"
  lst="$W/colmap/images_${pre}.txt"
  find "$W/frames" -maxdepth 1 -name "${pre}_*.jpg" -printf '%f\n' | sort > "$lst"
  if [ -f "$W/logs/feat_${pre}.ok" ] && [ "$(cat "$W/logs/feat_${pre}.ok")" = "$(md5sum < "$lst")" ]; then
    say "$pre features already done"
    return 0
  fi
  colmap feature_extractor --database_path "$W/colmap/database.db" --image_path "$W/frames" \
    --image_list_path "$lst" --ImageReader.single_camera 1 \
    --ImageReader.camera_model SIMPLE_RADIAL --ImageReader.camera_params "$params" \
    --SiftExtraction.use_gpu 0 --SiftExtraction.num_threads 6 \
    --SiftExtraction.peak_threshold 0.004 --SiftExtraction.max_num_features 6000 \
    > "$W/logs/feat_${pre}.log" 2>&1
  md5sum < "$lst" > "$W/logs/feat_${pre}.ok"
  say "$pre features: $(wc -l < "$lst") pictures"
}
feat s0m "1336.4314731305872,961.503,547.698,0.014311680517943962"
feat s0w "960.29626491131614,955.75,736.655,0.0015635539737646348"

say "waiting until the GPU is free"
while pgrep -f "simple_trainer.py|match_gpu.py|fly_one.py" >/dev/null; do sleep 30; done
say "matching the new pictures to the November room"
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
source "$GS/.venv/bin/activate"
cd "$GS"
python -u "$P/memories/tools/match_gpu.py" "$W/colmap/database.db" "$W/colmap/pairs_one_lounge.txt"
colmap matches_importer --database_path "$W/colmap/database.db" \
  --match_list_path "$W/colmap/pairs_one_lounge.txt" --match_type pairs \
  --SiftMatching.use_gpu 0 --TwoViewGeometry.max_num_trials 3000 \
  > "$W/logs/verify_one_lounge.log" 2>&1
say "matches verified"

say "placing the new pictures into the November model"
NOV=/tmp/nov_txt
if [ ! -f "$NOV/images.txt" ]; then
  mkdir -p "$NOV"
  colmap model_converter --input_path /root/cs152/work/_backup/student_lounge_4visits_20261201/colmap_final \
    --output_path "$NOV" --output_type TXT
fi
python3 "$P/scout/add_december.py" remap "$NOV" "$W/colmap/nov_ids" "$W/colmap/database.db"
rm -rf "$W/colmap/nov_bin" "$W/colmap/dec_reg"
mkdir -p "$W/colmap/nov_bin" "$W/colmap/dec_reg"
colmap model_converter --input_path "$W/colmap/nov_ids" --output_path "$W/colmap/nov_bin" --output_type BIN
REG=(--Mapper.ba_refine_focal_length 0 --Mapper.ba_refine_extra_params 0 --Mapper.ba_refine_principal_point 0)
if colmap image_registrator -h 2>&1 | grep -q fix_existing_images; then
  REG+=(--Mapper.fix_existing_images 1)
fi
colmap image_registrator --database_path "$W/colmap/database.db" --input_path "$W/colmap/nov_bin" \
  --output_path "$W/colmap/dec_reg" "${REG[@]}" > "$W/logs/register_one.log" 2>&1
rm -rf "$W/colmap/dec_reg_txt"
mkdir -p "$W/colmap/dec_reg_txt"
colmap model_converter --input_path "$W/colmap/dec_reg" --output_path "$W/colmap/dec_reg_txt" --output_type TXT
python3 "$P/scout/add_december.py" movement "$NOV" "$W/colmap/dec_reg_txt"
say "the November cameras stayed put"

python3 "$P/scout/place_on_timeline.py"
say "the renders share one room"

cp -f "$P/captures/student_lounge_3d.mp4" "$P/captures/student_lounge_november.mp4" || true
python -u "$P/scout/fly_one.py" "$W/flythrough.mp4" 48
cp -f "$W/flythrough.mp4" "$P/captures/student_lounge_3d.mp4"
say "time lapse is captures/student_lounge_3d.mp4"
