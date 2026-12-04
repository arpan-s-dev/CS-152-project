#!/usr/bin/env bash
# Train the three Dec 1 student lounge walks directly in the November space, so they line up with November.
# Their cameras come from colmap/dec_reg: every December picture registered into the November model, November fixed.
# For each visit: split it out (like memories/stages.py _split_one), train 30k steps with pose refinement (like
# _train_one), export to the viewer frame (like _export_splat). Then december_scene.py rewrites their scene entries.
# Only the pictures whose cameras pass walk_keep (december_scene.py) are trained: some December pictures registered
# with a wrong pose, and those smear the splat. Re-running skips a visit already trained on the filtered pictures.
# Log: ~/cs152/work/_exp/december_in_november.log
set -euo pipefail
P=/mnt/c/Users/ranji/152
W=/root/cs152/work/student_lounge
GS=/root/cs152/third_party/gsplat-v150
LOCK=/root/cs152/work/_exp/SCOUT_BUSY
LOG=/root/cs152/work/_exp/december_in_november.log
STEPS=30000
mkdir -p /root/cs152/work/_exp
exec >> "$LOG" 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }
export QT_QPA_PLATFORM=offscreen CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH

say "waiting for a quiet GPU"
while pgrep -f "simple_trainer.py|match_gpu.py|colmap mapper|colmap image_registrator|fly_one.py|flythrough.py" >/dev/null \
      || [ -f "$LOCK" ]; do sleep 30; done
touch "$LOCK"; trap 'rm -f "$LOCK"' EXIT

B=$W/_backup_december_$(date +%Y%m%d_%H%M)
mkdir -p "$B"
cp -a "$W/viewer_data/scene.json" "$B/"
for v in v5 v6 v7; do cp -a "$W/viewer_data/splats/$v.splat"* "$B/" 2>/dev/null || true; done
say "backed up the old December splats and scene.json to $B"

# every registered picture of the model, to know which ones to delete for each visit
python3 - "$W" <<'PY'
import sys
from pathlib import Path
w = Path(sys.argv[1])
lines = [l for l in open(w / "colmap/dec_reg_txt/images.txt") if not l.startswith("#")]
names = [lines[i].split()[9] for i in range(0, len(lines), 2) if len(lines[i].split()) >= 10]
(w / "colmap/dec_reg_names.txt").write_text("\n".join(names) + "\n")
print(f"registered pictures: {len(names)}")
PY

for pair in v5:d04 v6:d05 v7:d06; do
  v=${pair%%:*}; pre=${pair##*:}
  D=$W/dates/$v; R=$W/results/$v; CK=$R/ckpts/ckpt_$((STEPS - 1))_rank0.pt
  if [ -f "$CK" ] && [ -f "$R/filtered" ]; then say "$v: already trained"; else
    say "$v ($pre): split"
    rm -rf "$D"; mkdir -p "$D/images" "$D/sparse/0"
    /root/cs152/app-venv/bin/python "$P/scout/december_scene.py" keep "$pre" > "$D/mine.txt"
    grep -vxFf "$D/mine.txt" "$W/colmap/dec_reg_names.txt" > "$D/delete.txt"
    while read -r n; do ln "$W/frames/$n" "$D/images/$n"; done < "$D/mine.txt"
    ln -s images "$D/images_2"
    colmap image_deleter --input_path "$W/colmap/dec_reg" --output_path "$D/sparse/0" \
      --image_names_path "$D/delete.txt" > "$W/logs/split_$v.log" 2>&1
    say "$v: $(wc -l < "$D/mine.txt") of $(grep -c "^${pre}_" "$W/colmap/dec_reg_names.txt") pictures pass walk_keep, training $STEPS steps"
    rm -rf "$R"
    (cd "$GS" && .venv/bin/python examples/simple_trainer.py default --data_dir "$D" --data_factor 2 --result_dir "$R" \
      --max_steps $STEPS --eval_steps $STEPS --save_steps $STEPS --disable_viewer --pose_opt) > "$W/logs/train_$v.log" 2>&1
    say "$v: trained $(cat "$R/stats/val_step$((STEPS - 1)).json")"
    cp "$D/mine.txt" "$R/filtered"
  fi
  say "$v: export"
  (cd "$GS" && .venv/bin/python "$P/memories/tools/export_splat.py" "$D" "$CK" "$W/viewer_frame.json" \
    "$W/viewer_data/splats/$v.splat" 2 8.5372) | tail -1
done

source /root/cs152/app-venv/bin/activate
python3 "$P/scout/december_scene.py"
say "EXIT 0"
