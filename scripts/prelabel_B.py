#!/usr/bin/env python3
"""Pre-label source B (the noisy Roboflow-Instant dataset) with the clean A-only teacher.

For every B image the teacher predicts tight `display` / `serial` boxes. Predictions
are sanity-checked (size, overlap, missing class, OCR of the serial crop against the
serial digits embedded in the filename) and split into:
    bucket = "auto"   -> confident, sane boxes (train only, can be used directly)
    bucket = "review" -> must be reviewed by a human (all val/test images + flagged train)

Output: data/labeling/B/prelabels.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "gas_meter_det"
OUT_DIR = ROOT / "data" / "labeling" / "B"
CLASS_NAMES = ["display", "serial"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="models/trained/A_only_960_best.pt")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--conf", type=float, default=0.05)
    p.add_argument("--device", default="0")
    p.add_argument("--out", default=str(OUT_DIR))
    return p.parse_args()


def iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def filename_serial(file: str) -> str:
    """B filenames embed the meter serial: B_0036_04338425483_jpg.rf.<hash>.jpg"""
    m = re.match(r"^B_\d+_(\d+)_jpg", file)
    return m.group(1) if m else ""


def ocr_digits(im: Image.Image, box: list[float]) -> str:
    """Run tesseract on an upscaled, padded crop. box is normalized xyxy."""
    W, H = im.size
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    pad_x, pad_y = 0.25 * bw, 0.35 * bh
    crop = im.crop(
        (
            int(max(0, (x1 - pad_x)) * W),
            int(max(0, (y1 - pad_y)) * H),
            int(min(1, (x2 + pad_x)) * W),
            int(min(1, (y2 + pad_y)) * H),
        )
    ).convert("L")
    if crop.width < 2 or crop.height < 2:
        return ""
    target_h = 96
    scale = max(2.0, target_h / crop.height)
    crop = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))), Image.LANCZOS)
    crop = ImageOps.autocontrast(crop)
    crop = ImageOps.expand(crop, border=24, fill=255)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp = Path(f.name)
    try:
        crop.save(tmp)
        res = subprocess.run(
            ["tesseract", str(tmp), "stdout", "--psm", "7", "-c", "tessedit_char_whitelist=0123456789"],
            capture_output=True, text=True, timeout=30,
        )
        return re.sub(r"\D", "", res.stdout)
    except Exception:
        return ""
    finally:
        tmp.unlink(missing_ok=True)


def digits_match(a: str, b: str) -> bool | None:
    """Compare OCR digits with the serial from the filename (ignoring leading zeros)."""
    a, b = a.lstrip("0"), b.lstrip("0")
    if len(a) < 4:
        return None
    if a == b:
        return True
    if a in b or b in a:
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.75


def main() -> None:
    args = parse_args()
    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = ROOT / weights
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((DATA_DIR / "metadata.json").read_text())
    b_items = [m for m in meta if m["source"] == "B"]
    split_order = {"test": 0, "val": 1, "train": 2}
    b_items.sort(key=lambda m: (split_order[m["split"]], m["file"]))

    model = YOLO(str(weights))
    images = []
    flags_count: dict[str, int] = {}

    for i, m in enumerate(b_items, 1):
        path = DATA_DIR / "images" / m["split"] / m["file"]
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
        if m["split"] in ("val", "test"):
            flags.append("eval_split")

        # OCR check of the serial crop against the serial digits in the file name.
        # It is a SOFT signal only (tesseract is weak on tiny serials): it is shown in
        # the review UI but does not by itself send an image to manual review.
        fname_serial = filename_serial(m["file"])
        ocr_info = {"filename_serial": fname_serial, "crop_digits": "", "match": None}
        soft_flags: list[str] = []
        if 1 in by_cls:
            crop_digits = ocr_digits(im, by_cls[1]["xyxy"])
            match = digits_match(crop_digits, fname_serial) if fname_serial else None
            ocr_info = {"filename_serial": fname_serial, "crop_digits": crop_digits, "match": match}
            if match is False:
                soft_flags.append("ocr_mismatch")
            elif match is None and crop_digits:
                soft_flags.append("ocr_unclear")

        bucket = "auto" if (not flags and m["split"] == "train") else "review"
        for f in flags:
            flags_count[f] = flags_count.get(f, 0) + 1

        # Old (noisy) boxes for reference in the review UI.
        old_boxes = []
        lab = DATA_DIR / "labels" / m["split"] / f"{Path(m['file']).stem}.txt"
        if lab.exists():
            for line in lab.read_text().splitlines():
                p = line.split()
                if len(p) >= 5:
                    c, x, y, w, h = int(float(p[0])), *map(float, p[1:5])
                    old_boxes.append([c, round(x - w / 2, 5), round(y - h / 2, 5),
                                      round(x + w / 2, 5), round(y + h / 2, 5)])

        images.append(
            {
                "file": m["file"],
                "split": m["split"],
                "width": W,
                "height": H,
                "candidate_boxes": cand,
                "flags": flags + soft_flags,
                "hard_flags": flags,
                "bucket": bucket,
                "ocr": ocr_info,
                "old_boxes": old_boxes,
            }
        )
        if i % 25 == 0 or i == len(b_items):
            print(f"[{i}/{len(b_items)}] {m['split']:5s} {m['file'][:28]} bucket={bucket} flags={flags}")

    payload = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "teacher": str(weights.relative_to(ROOT)) if weights.is_relative_to(ROOT) else str(weights),
        "imgsz": args.imgsz,
        "conf_floor": args.conf,
        "classes": {0: "display", 1: "serial"},
        "images": images,
    }
    (out_dir / "prelabels.json").write_text(json.dumps(payload, indent=2))

    from collections import Counter

    print("\n=== prelabel summary ===")
    print("bucket:", dict(Counter(x["bucket"] for x in images)))
    print("bucket by split:", dict(Counter((x["split"], x["bucket"]) for x in images)))
    print("flags:", dict(sorted(flags_count.items(), key=lambda kv: -kv[1])))
    ocr_vals = Counter(x["ocr"]["match"] for x in images)
    print("ocr match (True/False/None):", dict(ocr_vals))
    print("saved ->", out_dir / "prelabels.json")


if __name__ == "__main__":
    main()
