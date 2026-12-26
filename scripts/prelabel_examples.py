#!/usr/bin/env python3
"""Pre-label the extra `example/` meter photos with the final v2 model for the review UI.

The example images are real target-domain photos (not part of training/test). They are
run through the trained detector so the web panel can show the predicted boxes; any
human corrections are saved separately to data/labeling/example/review.json.

Output: data/labeling/example/prelabels.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import Counter
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

from prelabel_B import CLASS_NAMES, iou, ocr_digits

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "example"
OUT_DIR = ROOT / "data" / "labeling" / "example"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="models/trained/v2_960_best.pt")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--conf", type=float, default=0.05)
    p.add_argument("--device", default="0")
    p.add_argument("--src", default=str(SRC_DIR))
    p.add_argument("--out", default=str(OUT_DIR))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = ROOT / weights
    src = Path(args.src)
    if not src.is_absolute():
        src = ROOT / src
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    model = YOLO(str(weights))
    images = []
    flags_count: dict[str, int] = {}

    for i, path in enumerate(files, 1):
        im = Image.open(path).convert("RGB")
        W, H = im.size
        res = model.predict(
            source=im, imgsz=args.imgsz, conf=args.conf, iou=0.5, max_det=20,
            device=args.device, end2end=False, verbose=False,
        )[0]

        best: dict[int, dict] = {}
        boxes = res.boxes
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for box, conf, cls in zip(xyxy, confs, clss):
                if cls not in (0, 1):
                    continue
                cls = int(cls)
                if cls not in best or conf > best[cls]["conf"]:
                    best[cls] = {
                        "cls": cls,
                        "name": CLASS_NAMES[cls],
                        "conf": round(float(conf), 4),
                        "xyxy": [round(float(box[0] / W), 6), round(float(box[1] / H), 6),
                                 round(float(box[2] / W), 6), round(float(box[3] / H), 6)],
                    }
        cand = [best[c] for c in sorted(best)]

        flags: list[str] = []
        by_cls = {b["cls"]: b for b in cand}
        for b in cand:
            x1, y1, x2, y2 = b["xyxy"]
            b["area_frac"] = round((x2 - x1) * (y2 - y1), 4)
            b["aspect"] = round((x2 - x1) * W / max(1e-6, (y2 - y1) * H), 2)
        if 0 not in by_cls:
            flags.append("no_display")
        else:
            d = by_cls[0]
            if d["conf"] < 0.55:
                flags.append("low_conf_display")
            if d["area_frac"] > 0.30:
                flags.append("display_large")
        if 1 not in by_cls:
            flags.append("no_serial")
        else:
            s = by_cls[1]
            if s["conf"] < 0.45:
                flags.append("low_conf_serial")
            if s["area_frac"] > 0.20:
                flags.append("serial_large")
            if s["aspect"] < 0.8 or s["aspect"] > 12:
                flags.append("serial_aspect")
        if 0 in by_cls and 1 in by_cls:
            ov = iou(by_cls[0]["xyxy"], by_cls[1]["xyxy"])
            if ov > 0.15:
                flags.append("overlap")

        # Informational OCR of the predicted serial crop (no serial in file names here).
        crop_digits = ocr_digits(im, by_cls[1]["xyxy"]) if 1 in by_cls else ""
        ocr_info = {"filename_serial": "", "crop_digits": crop_digits, "match": None}

        bucket = "auto" if not flags else "review"
        for f in flags:
            flags_count[f] = flags_count.get(f, 0) + 1

        images.append(
            {
                "file": path.name,
                "split": "example",
                "width": W,
                "height": H,
                "candidate_boxes": cand,
                "flags": flags,
                "hard_flags": flags,
                "bucket": bucket,
                "ocr": ocr_info,
                "old_boxes": [],
            }
        )
        if i % 50 == 0 or i == len(files):
            print(f"[{i}/{len(files)}] {path.name} bucket={bucket} flags={flags}")

    payload = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "teacher": str(weights.relative_to(ROOT)) if weights.is_relative_to(ROOT) else str(weights),
        "imgsz": args.imgsz,
        "conf_floor": args.conf,
        "classes": {0: "display", 1: "serial"},
        "dataset_label": "example",
        "image_root": str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src),
        "image_layout": "flat",
        "images": images,
    }
    (out_dir / "prelabels.json").write_text(json.dumps(payload, indent=2))

    print("\n=== example prelabel summary ===")
    print("images:", len(images))
    print("bucket:", dict(Counter(x["bucket"] for x in images)))
    print("flags:", dict(sorted(flags_count.items(), key=lambda kv: -kv[1])))
    print("saved ->", out_dir / "prelabels.json")


if __name__ == "__main__":
    main()
