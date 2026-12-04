#!/usr/bin/env bash
# Build a place from a Room Scout recording (both lenses), step by step. Each step is skipped when its output exists.
#   bash scout/build.sh <session> <place> [features|match|sfm|train|all]
# Heavy steps wait for other heavy jobs on this PC, and hold ~/cs152/work/_exp/SCOUT_BUSY while they run.
set -euo pipefail
SID=$1; PLACE=$2; STEP=${3:-all}
P=/mnt/c/Users/ranji/152; W=~/cs152/work/$PLACE; C=$W/colmap; DB=$C/database.db
GS=~/cs152/third_party/gsplat-v150; PY=$GS/.venv/bin/python; LOCK=~/cs152/work/_exp/SCOUT_BUSY
export QT_QPA_PLATFORM=offscreen
mkdir -p $C $W/logs
say() { echo "[$(date +%H:%M)] $*"; }
others() { pgrep -f "match_gpu.py|simple_trainer.py|colmap mapper|colmap matches_importer" | grep -v "^$$\$" || true; }
turn() {                                   # wait for a quiet PC, then take the lock
  while [ -n "$(others)" ]; do sleep 20; done
  touch $LOCK; trap 'rm -f $LOCK' EXIT
}
done_turn() { rm -f $LOCK; trap - EXIT; }

if [[ $STEP == features || $STEP == all ]]; then
  source ~/cs152/app-venv/bin/activate
  python $P/scout/prepare.py $P/captures/live/$SID $W | tee $W/logs/prepare.log
  # lens values come from the factory calibration (ultra-wide) and from ARCore (main); one camera per lens
  python - "$W" <<'PY' > $W/lenses.txt
import json, sys
items = json.load(open(f"{sys.argv[1]}/measured.json"))["items"]
for l in "mw":
    r = next((x for x in items if x["lens"] == l), None)
    if r:
        fx, fy, cx, cy = r["k"]
        print(l, f"{(fx + fy) / 2:.3f},{cx:.3f},{cy:.3f},0")
PY
  while read -r lens params; do
    [ -f $W/logs/feat_$lens.ok ] && [ "$(cat $W/logs/feat_$lens.ok)" == "$(md5sum < $W/list_s0$lens.txt)" ] && continue
    t=$(date +%s)
    # resumable: images already in the database are skipped by COLMAP
    cam=$(python3 $P/scout/camera_of.py "$DB" "$lens")      # pictures added later reuse the same lens
    colmap feature_extractor --database_path $DB --image_path $W/frames --image_list_path $W/list_s0$lens.txt \
      --ImageReader.single_camera 1 --ImageReader.existing_camera_id $cam --ImageReader.camera_model SIMPLE_RADIAL \
      --ImageReader.camera_params "$params" --SiftExtraction.use_gpu 0 --SiftExtraction.num_threads 5 \
      --SiftExtraction.peak_threshold 0.003 --SiftExtraction.max_num_features 8192 > $W/logs/feat_$lens.log 2>&1
    md5sum < $W/list_s0$lens.txt > $W/logs/feat_$lens.ok
    say "features $lens: $(wc -l < $W/list_s0$lens.txt) pictures in $(( $(date +%s) - t )) s"
  done < $W/lenses.txt
fi

if [[ $STEP == match || $STEP == all ]]; then
  turn; t=$(date +%s)
  $PY -I $P/memories/tools/match_gpu.py $DB $C/pairs.txt > $W/logs/match.log 2>&1 || { tail -3 $W/logs/match.log; exit 1; }
  tail -2 $W/logs/match.log; say "matching $(( $(date +%s) - t )) s"; t=$(date +%s)
  colmap matches_importer --database_path $DB --match_list_path $C/pairs.txt --match_type pairs --SiftMatching.use_gpu 0 \
    --SiftMatching.num_threads 16 > $W/logs/verify.log 2>&1
  say "verification $(( $(date +%s) - t )) s"; done_turn
fi

if [[ $STEP == sfm || $STEP == all ]]; then
  turn; t=$(date +%s); rm -rf $C/sfm; mkdir -p $C/sfm
  colmap mapper --database_path $DB --image_path $W/frames --output_path $C/sfm --Mapper.num_threads 16 \
    --Mapper.ba_refine_focal_length 1 --Mapper.ba_refine_extra_params 1 --Mapper.ba_global_images_ratio 1.2 \
    --Mapper.ba_global_points_ratio 1.2 > $W/logs/mapper.log 2>&1
  say "mapper $(( ($(date +%s) - t) / 60 )) min, models: $(ls $C/sfm | tr '\n' ' ')"; done_turn
fi

if [[ $STEP == train || $STEP == all ]]; then
  source ~/cs152/app-venv/bin/activate
  turn
  STEPS=30000; R=$W/result; CK=$R/ckpts/ckpt_$((STEPS - 1))_rank0.pt; t=$(date +%s)
  export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH
  if [ -f $CK ] && [ $CK -nt $C/sfm ]; then        # trained after the last camera model: only export again
    say "training: kept $(cat $R/stats/val_step$((STEPS - 1)).json)"
  else
    python $P/scout/finish.py place $W
    # The same training as every other place (memories/stages.py): default strategy, camera poses refined while
    # training, 30k steps. Every 8th picture is held out to measure quality. On the Nov 24 lounge recording, MCMC with
    # 20k steps and no pose refinement scored 21.8 dB; these settings scored 26.5 dB on the same pictures.
    (cd $GS && $PY examples/simple_trainer.py default --data_dir $W/scene --data_factor 2 --result_dir $R --max_steps $STEPS \
      --eval_steps $STEPS --save_steps $STEPS --disable_viewer --pose_opt) > $W/logs/train.log 2>&1 \
      || { tail -5 $W/logs/train.log; exit 1; }
    say "training $(( ($(date +%s) - t) / 60 )) min: $(cat $R/stats/val_step$((STEPS - 1)).json)"
  fi
  mkdir -p $W/viewer_data/splats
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
  (cd $GS && $PY $P/memories/tools/export_splat.py $W/scene $R/ckpts/ckpt_$((STEPS - 1))_rank0.pt $W/viewer_frame.json \
    $W/viewer_data/splats/v1.splat 2 $room) | tail -1
  python $P/scout/finish.py scene $W $P/scout/$PLACE.json
  done_turn
fi
