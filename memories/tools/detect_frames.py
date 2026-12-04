"""Find objects in a place's frames with an open-vocabulary detector (Grounding DINO), one JSON line per box.
Runs in the separate vision environment (~/cs152/third_party/vision/.venv: torch 2.4.1 + transformers 4.49), so the
pipeline's own environments stay untouched. The 3D placement and the comparison of visits are in find_changes.py.

Usage:
  python detect_frames.py <frames dir> <out.jsonl> [--every 2] [--limit 0] [--device auto] [--frames-list d00_00001.jpg ...]

Each line: {"frame": name, "label": text, "score": float, "box": [x0, y0, x1, y1]} in the frame's own pixels."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODEL = "IDEA-Research/grounding-dino-tiny"
# What to look for: the things the lounge's hand labels name, plus common room objects. Lower case, one per phrase.
VOCAB = ["safety vest", "wet floor sign", "coat rack", "vending machine", "bulletin board", "refrigerator",
         "microwave", "chair", "table", "sofa", "trash can", "backpack", "laptop", "person", "clock", "pillar"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--every", type=int, default=1, help="use every n-th frame")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many frames (0 = all)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--box-threshold", type=float, default=0.35)
    ap.add_argument("--text-threshold", type=float, default=0.25)
    ap.add_argument("--frames-list", nargs="*", default=None, help="only these frame names")
    ap.add_argument("--vocab", default="", help="comma-separated names to look for (default: VOCAB)")
    ap.add_argument("--ext", default="jpg", help="image extension in the frames dir (renders are png)")
    a = ap.parse_args()

    vocab = [v.strip() for v in a.vocab.split(",") if v.strip()] or VOCAB
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    names = a.frames_list or sorted(p.name for p in a.frames.glob(f"*.{a.ext}"))
    names = names[:: a.every]
    if a.limit:
        names = names[: a.limit]
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL).to(device).eval()
    prompt = ". ".join(vocab) + "."
    t0, boxes = time.time(), 0
    with a.out.open("w") as f, torch.no_grad():
        for i, name in enumerate(names):
            image = Image.open(a.frames / name).convert("RGB")
            inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
            outputs = model(**inputs)
            res = processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=a.box_threshold, text_threshold=a.text_threshold,
                target_sizes=[image.size[::-1]])[0]
            labels = res.get("text_labels", res.get("labels"))
            for label, score, box in zip(labels, res["scores"].tolist(), res["boxes"].tolist()):
                label = label.strip()
                if label not in vocab:                       # the model can merge phrases; keep only clean labels
                    label = next((v for v in vocab if v in label), None)
                if label:
                    f.write(json.dumps({"frame": name, "label": label, "score": round(score, 3),
                                        "box": [round(v, 1) for v in box]}) + "\n")
                    boxes += 1
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(names)} frames, {boxes} boxes, {time.time() - t0:.0f} s", flush=True)
    print(f"done: {len(names)} frames, {boxes} boxes, {time.time() - t0:.0f} s on {device} -> {a.out}")


if __name__ == "__main__":
    sys.exit(main())
