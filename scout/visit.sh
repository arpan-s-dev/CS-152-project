#!/usr/bin/env bash
# Add another recording of a place that build.sh made, as one more visit in the same 3D frame. Then train it, write the
# viewer files for every visit, and render a time-lapse video from spots that every visit filmed.
#   bash scout/visit.sh <session> <place> <prefix> <visit id> [first recording's visit id]
# Example: the first, dim walk of Room 326 joins the redo, and the redo becomes visit v2:
#   bash scout/visit.sh s20261130_150609 room_326 s1 v1 v2
# The first recording's cameras and lenses stay fixed, so its trained model stays valid and is not trained again.
set -euo pipefail
SID=$1; PLACE=$2; PRE=$3; VID=$4; FIRST=${5:-v1}
[ "$VID" != "$FIRST" ] || { echo "the new visit needs its own id"; exit 1; }
P=/mnt/c/Users/ranji/152; W=~/cs152/work/$PLACE; C=$W/colmap; DB=$C/database.db
GS=~/cs152/third_party/gsplat-v150; PY=$GS/.venv/bin/python; LOCK=~/cs152/work/_exp/SCOUT_BUSY
STEPS=30000; D=$W/dates/$VID; R=$W/results/$VID; NEW=$C/with_$PRE
export QT_QPA_PLATFORM=offscreen
mkdir -p $W/logs
say() { echo "[$(date +%H:%M)] $*"; }
others() { pgrep -f "colmap |match_gpu.py|simple_trainer.py|timelapse.py|flythrough.py|memories (run|build|stage)" | grep -v "^$$\$" || true; }
turn() { while [ -n "$(others)" ]; do sleep 20; done; touch $LOCK; trap 'rm -f $LOCK' EXIT; }
source ~/cs152/app-venv/bin/activate
say "waiting for a quiet PC (one heavy job at a time)"; turn

# 0. The first recording becomes one visit among several: dates/<first> and results/<first> point at its folders.
#    Its splat is copied to its new name; the old name keeps working until the new scene.json is written.
mkdir -p $W/dates $W/results
[ -e $W/dates/$FIRST ] || ln -s ../scene $W/dates/$FIRST
[ -e $W/results/$FIRST ] || ln -s ../result $W/results/$FIRST
S=$W/viewer_data/splats
[ -e $S/$FIRST.splat ] || { cp $S/v1.splat $S/$FIRST.splat; cp $S/v1.splat.json $S/$FIRST.splat.json; }

# 1. Pictures and features. Each lens reuses the camera that the first recording's model refined.
python $P/scout/prepare.py $P/captures/live/$SID $W $PRE | tee $W/logs/prepare_$PRE.log
for lens in m w; do
  L=$W/list_$PRE$lens.txt
  [ -s $L ] || continue
  [ -f $W/logs/feat_$PRE$lens.ok ] && [ "$(cat $W/logs/feat_$PRE$lens.ok)" == "$(md5sum < $L)" ] && continue
  cam=$(python3 $P/scout/camera_of.py $DB $lens); t=$(date +%s)
  colmap feature_extractor --database_path $DB --image_path $W/frames --image_list_path $L \
    --ImageReader.single_camera 1 --ImageReader.existing_camera_id $cam --ImageReader.camera_model SIMPLE_RADIAL \
    --SiftExtraction.use_gpu 0 --SiftExtraction.num_threads 5 --SiftExtraction.peak_threshold 0.003 \
    --SiftExtraction.max_num_features 8192 > $W/logs/feat_$PRE$lens.log 2>&1
  md5sum < $L > $W/logs/feat_$PRE$lens.ok
  say "features $PRE$lens: $(wc -l < $L) pictures in $(( $(date +%s) - t )) s"
done

# 2. Match the new pictures with each other and with the first recording. Pairs already matched are skipped.
turn; t=$(date +%s)
$PY -I $P/memories/tools/match_gpu.py $DB $C/pairs_$PRE.txt > $W/logs/match_$PRE.log 2>&1 || { tail -3 $W/logs/match_$PRE.log; exit 1; }
tail -1 $W/logs/match_$PRE.log
colmap matches_importer --database_path $DB --match_list_path $C/pairs_$PRE.txt --match_type pairs \
  --SiftMatching.use_gpu 0 --SiftMatching.num_threads 16 > $W/logs/verify_$PRE.log 2>&1
say "matching and verification $(( $(date +%s) - t )) s"

# 3. Place the new pictures in the existing model, then add points that only they see. Nothing else may move.
MODEL=$C/sfm/$(python3 -c "import json; print(json.load(open('$W/report.json'))['model'])")
rm -rf $NEW; mkdir -p $NEW/reg $NEW/tri
colmap image_registrator --database_path $DB --input_path $MODEL --output_path $NEW/reg \
  --Mapper.ba_refine_focal_length 0 --Mapper.ba_refine_extra_params 0 > $W/logs/register_$PRE.log 2>&1
colmap point_triangulator --database_path $DB --image_path $W/frames --input_path $NEW/reg --output_path $NEW/tri \
  --clear_points 0 --refine_intrinsics 0 > $W/logs/triangulate_$PRE.log 2>&1 || true
USE=$(python3 - $MODEL $NEW $PRE <<'PY'
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/mnt/c/Users/ranji/152/scout")
import finish as F
first, _ = F.read_model(Path(sys.argv[1]))
room = F.room_scale(np.array([p[0][:3, 3] for p in first.values()]))
for name in ("tri", "reg"):                       # prefer the model with the extra points, if it kept every camera
    d = Path(sys.argv[2]) / name
    if not (d / "images.bin").exists():
        continue
    poses, _ = F.read_model(d)
    moved = max(np.linalg.norm(first[n][0][:3, 3] - poses[n][0][:3, 3]) for n in first) / room
    new = sum(n.startswith(sys.argv[3]) for n in poses)
    print(f"{name}: placed {new} new pictures; the first recording's cameras moved {moved:.1e} rooms", file=sys.stderr)
    if moved < 1e-4:
        print(d)
        break
PY
)
[ -n "$USE" ] || { echo "the first recording's cameras moved; stopping"; exit 1; }

# 4. The new visit's training folder: its own pictures, and the shared model without the other recordings' pictures.
rm -rf $D; mkdir -p $D/images $D/sparse/0
python3 - $USE $PRE $W/frames $D <<'PY'
import os, sys
from pathlib import Path
sys.path.insert(0, "/mnt/c/Users/ranji/152/scout")
import finish as F
poses, _ = F.read_model(Path(sys.argv[1]))
pre, frames, d = sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
mine = [n for n in poses if n.startswith(pre)]
for n in mine:
    os.link(frames / n, d / "images" / n)
(d / "delete.txt").write_text("".join(n + "\n" for n in poses if not n.startswith(pre)))
print(f"training folder: {len(mine)} pictures")
PY
colmap image_deleter --input_path $USE --output_path $D/sparse/0 --image_names_path $D/delete.txt > $W/logs/split_$VID.log 2>&1
ln -s images $D/images_2

# 5. Train it the same way as the first recording (see build.sh), then export it for the viewer.
turn
export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH
CK=$R/ckpts/ckpt_$((STEPS - 1))_rank0.pt
rm -rf $R; t=$(date +%s)
(cd $GS && $PY examples/simple_trainer.py default --data_dir $D --data_factor 2 --result_dir $R --max_steps $STEPS \
  --eval_steps $STEPS --save_steps $STEPS --disable_viewer --pose_opt) > $W/logs/train_$VID.log 2>&1 \
  || { tail -5 $W/logs/train_$VID.log; exit 1; }
say "training $(( ($(date +%s) - t) / 60 )) min: $(cat $R/stats/val_step$((STEPS - 1)).json)"
room=$(python - "$W" <<'PY'
import json, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, "/mnt/c/Users/ranji/152/scout")
import finish as F
w = Path(sys.argv[1]); M = np.array(json.load(open(w / "viewer_frame.json")))
poses, _ = F.read_model(w / "scene" / "sparse" / "0")
print(F.room_scale(F.move(M, np.array([p[0][:3, 3] for p in poses.values()]))))
PY
)
(cd $GS && $PY $P/memories/tools/export_splat.py $D $CK $W/viewer_frame.json $S/$VID.splat 2 $room) | tail -1

# 6. The viewer files with every visit, then the time-lapse video.
python $P/scout/finish.py scene $W $P/scout/$PLACE.json
python $P/scout/finish.py spots $W $P/scout/$PLACE.json $W/spots.json
(cd $GS && $PY $P/memories/tools/timelapse.py $W $W/spots.json $W/viewer_data/timelapse.mp4) > $W/logs/timelapse.log 2>&1 \
  || { tail -5 $W/logs/timelapse.log; exit 1; }
tail -1 $W/logs/timelapse.log
say "visit $VID added to $PLACE"
