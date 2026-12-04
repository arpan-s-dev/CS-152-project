#!/usr/bin/env bash
# Add the three December 1 lounge walks to the November model that is already trained.
# November splats stay as they are. December pictures are registered into that same room, then trained.
set -euo pipefail
P=/mnt/c/Users/ranji/152
W=/root/cs152/work/student_lounge
DEC=/root/cs152/work/lounge_dec1
LOG=~/cs152/work/_exp/add_december.log
GS=~/cs152/third_party/gsplat-v150
mkdir -p ~/cs152/work/_exp "$W/logs"
exec >> "$LOG" 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }
gpu_busy() { pgrep -f "match_gpu.py|simple_trainer.py|flythrough.py" >/dev/null; }

say "linking the 7:08 and 7:42 pictures next to the November frames"
python3 - <<'PY'
import os
from pathlib import Path
src = Path("/root/cs152/work/lounge_dec1/frames")
dst = Path("/root/cs152/work/student_lounge/frames")
n = 0
for old, new in (("d01_", "d05_"), ("d02_", "d06_")):
    for f in src.glob(old + "*.jpg"):
        target = dst / (new + f.name[len(old):])
        if not target.exists():
            os.link(f, target)
        n += 1
print(f"december pictures ready: {n}")
PY

say "features for the pictures that are not in the database yet"
source ~/cs152/app-venv/bin/activate
for pre in d05 d06; do
  lst=$W/colmap/images_$pre.txt
  find $W/frames -maxdepth 1 -name "${pre}_*.jpg" -printf '%f\n' | sort > "$lst"
  if [ -f $W/logs/feat_$pre.ok ] && [ "$(cat $W/logs/feat_$pre.ok)" = "$(md5sum < "$lst")" ]; then
    say "$pre features already done"
    continue
  fi
  colmap feature_extractor --database_path $W/colmap/database.db --image_path $W/frames \
    --image_list_path "$lst" --ImageReader.single_camera 1 --ImageReader.existing_camera_id 8 \
    --ImageReader.camera_model SIMPLE_RADIAL --SiftExtraction.use_gpu 0 --SiftExtraction.num_threads 6 \
    --SiftExtraction.peak_threshold 0.004 --SiftExtraction.max_num_features 6000 \
    > $W/logs/feat_$pre.log 2>&1
  md5sum < "$lst" > $W/logs/feat_$pre.ok
  say "$pre features: $(wc -l < "$lst") pictures"
done

say "waiting for the GPU"
while gpu_busy; do sleep 20; done

say "matching the December pictures to the November room"
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
source $GS/.venv/bin/activate
cd $GS
python -u $P/memories/tools/match_gpu.py $W/colmap/database.db $W/colmap/pairs_december.txt
colmap matches_importer --database_path $W/colmap/database.db --match_list_path $W/colmap/pairs_december.txt \
  --match_type pairs --SiftMatching.use_gpu 0 --TwoViewGeometry.max_num_trials 3000 \
  > $W/logs/verify_december.log 2>&1
say "matches verified"

say "placing December into the November model"
NOV=/tmp/nov_txt
if [ ! -f $NOV/images.txt ]; then
  mkdir -p $NOV
  colmap model_converter --input_path /root/cs152/work/_backup/student_lounge_4visits_20261201/colmap_final \
    --output_path $NOV --output_type TXT
fi
python3 $P/scout/add_december.py remap $NOV $W/colmap/nov_ids $W/colmap/database.db
rm -rf $W/colmap/nov_bin $W/colmap/dec_reg
mkdir -p $W/colmap/nov_bin $W/colmap/dec_reg
colmap model_converter --input_path $W/colmap/nov_ids --output_path $W/colmap/nov_bin --output_type BIN
REG=(--Mapper.ba_refine_focal_length 0 --Mapper.ba_refine_extra_params 0 --Mapper.ba_refine_principal_point 0)
if colmap image_registrator -h 2>&1 | grep -q fix_existing_images; then
  REG+=(--Mapper.fix_existing_images 1)
fi
colmap image_registrator --database_path $W/colmap/database.db --input_path $W/colmap/nov_bin \
  --output_path $W/colmap/dec_reg "${REG[@]}" > $W/logs/register_december.log 2>&1
rm -rf $W/colmap/dec_reg_txt
mkdir -p $W/colmap/dec_reg_txt
colmap model_converter --input_path $W/colmap/dec_reg --output_path $W/colmap/dec_reg_txt --output_type TXT
python3 $P/scout/add_december.py movement $NOV $W/colmap/dec_reg_txt
say "December is in the November room"

python3 - <<'PY'
from pathlib import Path
text = Path("/root/cs152/work/student_lounge/colmap/dec_reg_txt/images.txt").read_text().splitlines()
names = [l.split()[-1] for l in text if l.endswith(".jpg") and len(l.split()) == 10]
from collections import Counte
print(Counter(n.split("_")[0] for n in names if n.startswith("d0")))
PY

for spec in v5:d04 v6:d05 v7:d06; do
  vid=${spec%%:*}; pre=${spec##*:}
  D=$W/dates/$vid
  rm -rf "$D"
  mkdir -p "$D/images" "$D/sparse/0"
  python3 - "$pre" "$D" <<'PY'
import os, sys
from pathlib import Path
pre, dest = sys.argv[1], Path(sys.argv[2])
frames = Path("/root/cs152/work/student_lounge/frames")
reg = Path("/root/cs152/work/student_lounge/colmap/dec_reg_txt/images.txt").read_text().splitlines()
names = [l.split()[-1] for l in reg if len(l.split()) == 10 and l.split()[-1].startswith(pre + "_")]
for n in names:
    os.link(frames / n, dest / "images" / n)
alln = [l.split()[-1] for l in reg if len(l.split()) == 10 and l.split()[-1].endswith(".jpg")]
(dest / "delete.txt").write_text("".join(n + "\n" for n in alln if not n.startswith(pre + "_")))
print(f"{pre}: {len(names)} pictures to train")
PY
  colmap image_deleter --input_path $W/colmap/dec_reg --output_path $D/sparse/0 \
    --image_names_path $D/delete.txt > $W/logs/split_$vid.log 2>&1
  ln -s images $D/images_2
done

say "training the three December visits"
export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH
cd $GS
for vid in v5 v6 v7; do
  while gpu_busy; do say "waiting for the GPU before $vid"; sleep 20; done
  R=$W/results/$vid
  rm -rf "$R"
  python -u examples/simple_trainer.py default --data_dir $W/dates/$vid --data_factor 2 --result_dir $R \
    --max_steps 30000 --eval_steps 30000 --save_steps 30000 --disable_viewer --pose_opt \
    > $W/logs/train_$vid.log 2>&1
  CK=$R/ckpts/ckpt_29999_rank0.pt
  python $P/memories/tools/export_splat.py $W/dates/$vid $CK $W/viewer_frame.json \
    $W/viewer_data/splats/$vid.splat 2 8.5372
  say "$vid exported"
done

python3 $P/scout/add_december.py scene $W/colmap/dec_reg_txt $W
say "December is on the November timeline"
