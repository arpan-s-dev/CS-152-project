#!/usr/bin/env bash
# Rebuild a Room Scout place that has several visits in its json.
# The first visit may already be in the work dir. Each later visit is named by "session" and "prefix".
# One heavy step at a time. Does not start while the lounge build or another trainer is running.
#   bash scout/build_visits.sh room_326
set -euo pipefail
PLACE=${1:?place name, e.g. room_326}
P=/mnt/c/Users/ranji/152
W=~/cs152/work/$PLACE
SPEC=$P/scout/$PLACE.json
C=$W/colmap
DB=$C/database.db
GS=~/cs152/third_party/gsplat-v150
PY=$GS/.venv/bin/python
export QT_QPA_PLATFORM=offscreen
mkdir -p $C $W/logs
say() { echo "[$(date +%H:%M)] $*"; }
busy() { pgrep -f "memories build places/student_lounge|match_gpu.py|simple_trainer.py|colmap mapper|colmap matches_importer" || true; }
while [ -n "$(busy)" ]; do say "waiting, another heavy job is running"; sleep 30; done

source ~/cs152/app-venv/bin/activate
python - "$SPEC" "$P" "$W" <<'PY'
import json, sys
from pathlib import Path
spec, root, work = map(Path, sys.argv[1:4])
info = json.loads(spec.read_text())
live = root / "captures" / "live"
measured = json.loads((work / "measured.json").read_text())["session"]
for v in info["visits"]:
    sid = v.get("session")
    if not sid:
        continue
    got = json.loads((live / sid / "session.json").read_text())["id"]
    # the visit already on disk (prefix s0) must be the session its json names
    if v["prefix"] == "s0" and got != measured:
        raise SystemExit(f"{sid} is session {got}, but {work}/measured.json is {measured}")
    print(f"{v['prefix']} {sid} {got}")
PY

# copy any visit that is not in the work dir yet
python - "$SPEC" "$P" "$W" <<'PY'
import json, subprocess, sys
from pathlib import Path
spec, root, work = map(Path, sys.argv[1:4])
info = json.loads(spec.read_text())
live = root / "captures" / "live"
for v in info["visits"]:
    sid = v.get("session")
    prefix = v["prefix"]
    marker = work / ("measured.json" if prefix == "s0" else f"measured_{prefix}.json")
    if marker.exists():
        print(f"{prefix}: already prepared")
        continue
    subprocess.check_call(["python", str(root / "scout" / "prepare.py"), str(live / sid), str(work), prefix])
PY

# one camera per lens, shared by every visit. s0 already owns that camera.
if [ ! -f $W/lenses.txt ]; then
  python - "$W" <<'PY' > $W/lenses.txt
import json, sys
items = json.load(open(f"{sys.argv[1]}/measured.json"))["items"]
for l in "mw":
    r = next((x for x in items if x["lens"] == l), None)
    if r:
        fx, fy, cx, cy = r["k"]
        print(l, f"{(fx + fy) / 2:.3f},{cx:.3f},{cy:.3f},0")
PY
fi

while read -r lens params; do
  for list in $W/list_*${lens}.txt; do
    tag=$(basename "$list" .txt)          # list_s1m -> list_s1m
    [ -f $W/logs/feat_$tag.ok ] && [ "$(cat $W/logs/feat_$tag.ok)" = "$(md5sum < "$list")" ] && continue
    cam=$(python3 $P/scout/camera_of.py "$DB" "$lens")
    say "features $tag, camera $cam, $(wc -l < "$list") pictures"
    colmap feature_extractor --database_path $DB --image_path $W/frames --image_list_path "$list" \
      --ImageReader.single_camera 1 --ImageReader.existing_camera_id $cam --ImageReader.camera_model SIMPLE_RADIAL \
      --ImageReader.camera_params "$params" --SiftExtraction.use_gpu 0 --SiftExtraction.num_threads 5 \
      --SiftExtraction.peak_threshold 0.003 --SiftExtraction.max_num_features 8192 > $W/logs/feat_$tag.log 2>&1
    md5sum < "$list" > $W/logs/feat_$tag.ok
  done
done < $W/lenses.txt

say "matching"
$PY -I $P/memories/tools/match_gpu.py $DB $C/pairs.txt > $W/logs/match.log 2>&1 || { tail -5 $W/logs/match.log; exit 1; }
tail -2 $W/logs/match.log
colmap matches_importer --database_path $DB --match_list_path $C/pairs.txt --match_type pairs \
  --SiftMatching.use_gpu 0 --SiftMatching.num_threads 16 > $W/logs/verify.log 2>&1
say "mapper"
rm -rf $C/sfm
mkdir -p $C/sfm
colmap mapper --database_path $DB --image_path $W/frames --output_path $C/sfm --Mapper.num_threads 16 \
  --Mapper.ba_refine_focal_length 1 --Mapper.ba_refine_extra_params 1 --Mapper.ba_global_images_ratio 1.2 \
  --Mapper.ba_global_points_ratio 1.2 > $W/logs/mapper.log 2>&1
say "mapper done: $(ls $C/sfm | tr '\n' ' ')"

python $P/scout/finish.py place $W
python $P/scout/finish.py split $W $SPEC

STEPS=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["steps"])' $SPEC)
export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH
mapfile -t IDS < <(python -c 'import json,sys; print("\n".join(v["id"] for v in sorted(json.load(open(sys.argv[1]))["visits"], key=lambda v: v["when"])))' $SPEC)
for id in "${IDS[@]}"; do
  R=$W/results/$id
  CK=$R/ckpts/ckpt_$((STEPS - 1))_rank0.pt
  if [ -f $CK ] && [ $CK -nt $C/sfm ]; then
    say "$id training kept"
  else
    say "training $id"
    (cd $GS && $PY examples/simple_trainer.py default --data_dir $W/dates/$id --data_factor 2 --result_dir $R \
      --max_steps $STEPS --eval_steps $STEPS --save_steps $STEPS --disable_viewer --pose_opt) > $W/logs/train_$id.log 2>&1 \
      || { tail -8 $W/logs/train_$id.log; exit 1; }
  fi
done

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
mkdir -p $W/viewer_data/splats
for id in "${IDS[@]}"; do
  say "export $id"
  (cd $GS && $PY $P/memories/tools/export_splat.py $W/dates/$id $W/results/$id/ckpts/ckpt_$((STEPS - 1))_rank0.pt \
    $W/viewer_frame.json $W/viewer_data/splats/$id.splat 2 $room) | tail -1
done
python $P/scout/finish.py scene $W $SPEC
say "room $PLACE is in the viewer"
