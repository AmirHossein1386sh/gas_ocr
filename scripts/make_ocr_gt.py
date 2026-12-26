#!/usr/bin/env python3
"""Bootstrap OCR ground-truth file for the 112-image v3 test set.

Runs the engine on every test image, saves readable crop images for the local
review UI and writes ``data/gt/ocr_gt.json``. Existing user reviews/corrections
are preserved unless ``--overwrite-user`` is passed.

GT value conventions:
  * display: 7-8 digit wheel string without decimal point (e.g. "00041838"),
    or "?" when the reviewer marks it unreadable.
  * serial: printed serial digits (may be shorter/longer than 8), or "" when
    there is no serial plate, or "?" when unreadable.

The ``auto`` values are engine/provisional labels, NOT human truth. The review
UI (scripts/review_ocr_gt.py) lets the user verify/correct them; evaluation
reports auto-GT and user-confirmed metrics separately.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gas_engine import MeterEngine  # noqa: E402
from gas_engine.image_io import load_image  # noqa: E402

V3 = ROOT / "data" / "processed" / "gas_meter_det_v3"
GT_DIR = ROOT / "data" / "gt"
GT_FILE = GT_DIR / "ocr_gt.json"
CROPS = GT_DIR / "crops"
VIS = GT_DIR / "vis"


def load_gt_boxes() -> dict[str, dict[str, list[float]]]:
    out: dict[str, dict[str, list[float]]] = {}
    for lp in sorted((V3 / "labels" / "test").glob("*.txt")):
        boxes: dict[str, list[float]] = {}
        for line in lp.read_text().splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            cls = int(float(p[0]))
            cx, cy, w, h = [float(x) for x in p[1:5]]
            name = {0: "display", 1: "serial"}.get(cls)
            if name is None:
                continue
            box = [max(0.0, cx - w / 2), max(0.0, cy - h / 2), min(1.0, cx + w / 2), min(1.0, cy + h / 2)]
            if name not in boxes or (box[2] - box[0]) * (box[3] - box[1]) > (boxes[name][2] - boxes[name][0]) * (boxes[name][3] - boxes[name][1]):
                boxes[name] = box
        out[lp.stem] = boxes
    return out


def save_crop(path: Path, img: np.ndarray, target_h: int = 180, max_scale: float = 3.0) -> None:
    h, w = img.shape[:2]
    scale = min(max_scale, max(1.0, target_h / max(1, h)))
    out = cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_CUBIC)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 92])


def save_full_vis(path: Path, img_up: np.ndarray, dets: dict[str, Any], title: str) -> None:
    vis = img_up.copy()
    h, w = vis.shape[:2]
    for name, det in dets.items():
        x1, y1, x2, y2 = [int(round(v)) for v in det.xyxy]
        color = (0, 165, 255) if name == "display" else (255, 0, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, max(2, int(round(w / 500))))
    max_side = 1100
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        vis = cv2.resize(vis, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), vis, [cv2.IMWRITE_JPEG_QUALITY, 86])


def pick_display_auto(res: dict[str, Any]) -> str:
    d = res.get("display", {})
    digits = "".join(ch for ch in str(d.get("digits", "")) if ch.isdigit())
    if 7 <= len(digits) <= 8:
        return digits
    for c in d.get("candidates", []):
        cd = "".join(ch for ch in str(c.get("digits", "")) if ch.isdigit())
        if 7 <= len(cd) <= 8 and c.get("valid"):
            return cd
    return ""


def pick_serial_auto(res: dict[str, Any]) -> str:
    s = res.get("serial", {})
    for c in [s] + list(s.get("candidates", [])):
        txt = str(c.get("text") or c.get("digits") or "")
        digits = "".join(ch for ch in txt if ch.isdigit())
        if len(digits) >= 8:
            return digits
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--overwrite-user", action="store_true", help="discard existing user reviews")
    ap.add_argument("--only", default=None, help="comma-separated image filenames (for partial refresh)")
    ap.add_argument("--no-images", action="store_true", help="do not rewrite crop/vis images")
    args = ap.parse_args()

    split = json.loads((GT_DIR / "test_split.json").read_text())
    meta = {m["file"]: m for m in json.loads((V3 / "metadata.json").read_text()) if m["split"] == "test"}
    gt_boxes = load_gt_boxes()
    existing: dict[str, Any] = {}
    if GT_FILE.exists():
        existing = json.loads(GT_FILE.read_text()).get("images", {})
    only = set(args.only.split(",")) if args.only else None

    engine = MeterEngine(args.config)
    images: dict[str, Any] = dict(existing)
    files = sorted(split.keys())
    todo = [f for f in files if only is None or f in only]
    t0 = time.time()
    for n, f in enumerate(todo, 1):
        path = V3 / "images" / "test" / f
        res = engine.analyze_path(path)
        stem = Path(f).stem
        dbg = engine._last_debug
        if not args.no_images:
            crops = dbg.get("crops", {})
            if "display_tight" in crops:
                save_crop(CROPS / f"{stem}_display.jpg", crops["display_tight"], target_h=180, max_scale=3.0)
            if "serial_padded" in crops:
                save_crop(CROPS / f"{stem}_serial.jpg", crops["serial_padded"], target_h=110, max_scale=3.0)
            save_full_vis(VIS / f"{stem}_full.jpg", dbg.get("image_upright"), dbg.get("detections", {}), f)

        d, s = res["display"], res["serial"]
        auto_disp = pick_display_auto(res)
        auto_ser = pick_serial_auto(res)
        old = existing.get(f, {})
        # Preserve user review fields unless explicitly reset.
        def keep(field: str, key: str, default: Any) -> Any:
            if args.overwrite_user:
                return default
            return old.get(field, {}).get(key, default)

        item = {
            "file": f,
            "split": split[f]["split"],
            "source": split[f]["source"],
            "gt_boxes_norm": gt_boxes.get(stem, {}),
            "display": {
                "auto": auto_disp,
                "engine_digits": d.get("digits", ""),
                "engine_value": d.get("value_str", ""),
                "engine_status": d.get("status"),
                "engine_accepted": bool(d.get("accepted", False)),
                "engine_conf": d.get("effective_conf", 0.0),
                "method": d.get("method"),
                "filters": d.get("filters", []),
                "candidates": [c.get("digits", "") + "|" + str(c.get("method", "")) + "|" + str(c.get("effective_conf", "")) for c in d.get("candidates", [])[:3]],
                "user": keep("display", "user", None),
                "user_unreadable": keep("display", "user_unreadable", False),
                "confirmed": keep("display", "confirmed", False),
            },
            "serial": {
                "auto": auto_ser,
                "engine_text": s.get("text", ""),
                "engine_status": s.get("status"),
                "engine_accepted": bool(s.get("accepted", False)),
                "engine_conf": s.get("effective_conf", 0.0),
                "method": s.get("method"),
                "filters": s.get("filters", []),
                "candidates": [str(c.get("text") or "") + "|" + str(c.get("effective_conf", "")) for c in s.get("candidates", [])[:3]],
                "user": keep("serial", "user", None),
                "user_unreadable": keep("serial", "user_unreadable", False),
                "user_absent": keep("serial", "user_absent", False),
                "confirmed": keep("serial", "confirmed", False),
            },
            "reviewed": (False if args.overwrite_user else old.get("reviewed", False)),
            "files": {
                "full": f"vis/{stem}_full.jpg",
                "display_crop": f"crops/{stem}_display.jpg",
                "serial_crop": f"crops/{stem}_serial.jpg",
            },
            "engine": {
                "status": res.get("status"),
                "warnings": res.get("warnings", []),
                "orientation_applied": res.get("image", {}).get("orientation_applied"),
                "orientation_conf": res.get("image", {}).get("orientation", {}).get("confidence"),
                "quality_flags": res.get("quality", {}).get("flags", []),
                "timings_ms": res.get("timings_ms", {}),
            },
        }
        images[f] = item
        if n % 10 == 0 or n == len(todo):
            print(f"[{n}/{len(todo)}] {f} status={res['status']} disp={auto_disp or '-'} ser={auto_ser or '-'} elapsed={time.time() - t0:.0f}s", flush=True)

    # Make sure all files exist if only a subset was refreshed.
    for f in files:
        if f not in images:
            raise SystemExit(f"missing GT entry for {f} (run without --only first)")
    out = {
        "schema_version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "auto values are provisional engine outputs; user fields are human-verified labels. display='?' or serial='?' means unreadable; serial='' means no serial on the meter.",
        "engine_versions": res.get("versions", {}) if 'res' in locals() else {},
        "images": {f: images[f] for f in files},
    }
    GT_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = GT_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    tmp.replace(GT_FILE)
    reviewed = sum(1 for f in files if images[f].get("reviewed"))
    print(f"wrote {GT_FILE} ({len(files)} images, reviewed={reviewed})", flush=True)


if __name__ == "__main__":
    main()
