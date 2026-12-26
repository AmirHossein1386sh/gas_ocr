#!/usr/bin/env python3
"""Generate deterministic golden vectors for unit/integration tests.

Run with the engine venv:
    .venv/bin/python scripts/make_golden.py

Writes:
    tests/golden.json
    tests/fixtures/serial_crop.jpg
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gas_engine import MeterEngine  # noqa: E402
from gas_engine.detector import OnnxDetector  # noqa: E402
from gas_engine.image_io import load_image, rotate_clockwise  # noqa: E402
from gas_engine.orientation import OrientationClassifier  # noqa: E402
from gas_engine.postprocess import clean_display, clean_serial  # noqa: E402

V3_TEST = ROOT / "data" / "processed" / "gas_meter_det_v3" / "images" / "test"
FIX = ROOT / "tests" / "fixtures"
GOLDEN = ROOT / "tests" / "golden.json"


def main() -> int:
    FIX.mkdir(parents=True, exist_ok=True)
    gt_path = ROOT / "data" / "gt" / "test_split.json"
    test_files = sorted(json.loads(gt_path.read_text()).keys()) if gt_path.exists() else sorted(p.name for p in V3_TEST.glob("*.jpg"))
    engine = MeterEngine()

    # ---- postprocess cases ----
    serial_cases = []
    for raw in ["No20240404195529", "Serial No. 003604338425483", "S/N: 0815 1111", "ABC", "12345678", "No.", "20261125613500"]:
        r = clean_serial(raw)
        serial_cases.append({"raw": raw, "text": r["text"], "valid": r["valid"], "penalty": r["penalty"]})
    display_cases = []
    for raw in ["00041838", "08151111", "00909065", "08151.111", "G4Slt83=1403", "0041838", "1234"]:
        r = clean_display(raw)
        display_cases.append({"raw": raw, "digits": r["digits"], "value_str": r["value_str"], "valid": r["valid"], "penalty": r["penalty"]})

    # ---- detector golden (2 test images) ----
    det = OnnxDetector(engine.cfg.asset("detector"), imgsz=960, conf_threshold=0.25, iou_threshold=0.70)
    det_cases = []
    for f in test_files[:2]:
        img = rotate_clockwise(load_image(V3_TEST / f), 0)
        # use engine orientation correction so the golden covers the full path
        info = engine.orientation.classify(img)
        from gas_engine.image_io import rotate_correct

        up = rotate_correct(img, info["k"])
        dets = det.detect(up)
        det_cases.append(
            {
                "image": str((V3_TEST / f).relative_to(ROOT)),
                "orientation_k": int(info["k"]),
                "detections": {d.name: {"conf": round(float(d.conf), 5), "xyxy": [round(float(v), 3) for v in d.xyxy]} for d in dets},
            }
        )

    # ---- orientation golden (4 test images) ----
    ori = OrientationClassifier(engine.cfg.asset("orientation"), imgsz=256)
    ori_cases = []
    for f in test_files[:4]:
        raw = load_image(V3_TEST / f)
        info = ori.classify(raw)
        ori_cases.append(
            {
                "image": str((V3_TEST / f).relative_to(ROOT)),
                "k": int(info["k"]),
                "confidence": round(float(info["confidence"]), 6),
                "margin": round(float(info.get("margin", 0.0)), 6),
                "probs": info["probs"],
            }
        )

    # ---- serial OCR fixture + golden ----
    serial_fixture = "tests/fixtures/serial_crop.jpg"
    res1 = engine.analyze_path(str(ROOT / "example" / "20261208_151536.jpg"))
    serial_img = engine._last_debug["crops"]["serial_padded"]
    cv2.imwrite(str(ROOT / serial_fixture), serial_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    fixture_img = load_image(ROOT / serial_fixture)
    s_text, s_conf = engine.ocr.recognize_rec(np.ascontiguousarray(fixture_img))
    ocr_serial = {"file": serial_fixture, "raw_text": s_text, "conf": round(float(s_conf), 6)}

    # ---- slot CNN golden (deterministic input) ----
    slot_cnn = None
    slot_onnx = engine.cfg.asset("slot_cnn") if "slot_cnn" in engine.cfg.raw.get("paths", {}) else None
    if slot_onnx is not None and Path(slot_onnx).exists():
        import onnxruntime as ort

        sess = ort.InferenceSession(str(slot_onnx), providers=["CPUExecutionProvider"])
        x = np.zeros((1, 1, 48, 40), dtype=np.float32)
        # deterministic synthetic vertical bar akin to a digit stroke
        x[0, 0, 8:40, 17:23] = 1.5
        names = [o.name for o in sess.get_outputs()]
        ys = sess.run(names, {sess.get_inputs()[0].name: x})
        by_name = dict(zip(names, ys))
        if len(names) == 1:
            slot_cnn = {
                "input": "1x1x48x40 zeros with [8:40,17:23]=1.5",
                "outputs": names,
                "logits": {"logits": [round(float(v), 6) for v in ys[0][0]]},
                "argmax": {"logits": int(np.argmax(ys[0][0]))},
            }
        else:
            slot_cnn = {
                "input": "1x1x48x40 zeros with [8:40,17:23]=1.5",
                "outputs": names,
                "logits": {n: [round(float(v), 6) for v in by_name[n][0]] for n in names},
                "argmax": {n: int(np.argmax(by_name[n][0])) for n in names},
            }

    # ---- pipeline golden on examples ----
    pipe = []
    for name in ["20261208_151536.jpg", "20261208_151930.jpg", "20261208_152403.jpg", "20261208_152107.jpg"]:
        p = ROOT / "example" / name
        if not p.exists():
            continue
        r = engine.analyze_path(str(p))
        pipe.append(
            {
                "image": f"example/{name}",
                "status": r["status"],
                "action": r["action"],
                "message_code": r["message_code"],
                "confidence": r["confidence"],
                "warnings": r["warnings"],
                "orientation_applied": r["image"]["orientation_applied"],
                "orientation": {
                    "k": r["image"]["orientation"].get("k"),
                    "method": r["image"]["orientation"].get("method"),
                    "confidence": r["image"]["orientation"].get("confidence"),
                    "margin": r["image"]["orientation"].get("margin"),
                    "ambiguous": r["image"]["orientation"].get("ambiguous"),
                },
                "display": {
                    "status": r["display"]["status"],
                    "accepted": r["display"]["accepted"],
                    "digits": r["display"].get("digits", ""),
                    "value_str": r["display"].get("value_str", ""),
                    "ocr_conf": r["display"].get("ocr_conf", 0.0),
                    "effective_conf": r["display"].get("effective_conf", 0.0),
                    "method": r["display"].get("method"),
                    "grid": r["display"].get("slot_grid"),
                    "last_wheel_estimated": r["display"].get("last_wheel_estimated", False),
                    "transition_slots": r["display"].get("transition_slots", 0),
                },
                "serial": {
                    "status": r["serial"]["status"],
                    "accepted": r["serial"]["accepted"],
                    "text": r["serial"].get("text", ""),
                    "ocr_conf": r["serial"].get("ocr_conf", 0.0),
                    "effective_conf": r["serial"].get("effective_conf", 0.0),
                    "method": r["serial"].get("method"),
                    "filters": r["serial"].get("filters", []),
                },
                "boxes": {k: v["box"] for k, v in r.get("detections", {}).items()},
            }
        )

    doc: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine_version": engine._versions(),
        "postprocess": {"serial_cases": serial_cases, "display_cases": display_cases},
        "detector": det_cases,
        "orientation": ori_cases,
        "ocr_serial": ocr_serial,
        "slot_cnn": slot_cnn,
        "pipeline": pipe,
    }
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text(json.dumps(doc, ensure_ascii=False, indent=2))
    print(f"wrote {GOLDEN.relative_to(ROOT)} and {serial_fixture}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
