#!/usr/bin/env python3
"""Build (or verify) the engine asset manifest with hashes and model specs.

Run with the engine venv (uses onnx + onnxruntime for metadata):
    .venv/bin/python scripts/build_manifest.py
    .venv/bin/python scripts/build_manifest.py --check

Output: assets/engine/v1/manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import onnx
from onnx import helper

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "engine" / "v1"
MANIFEST = ASSETS / "manifest.json"
CONFIG = ROOT / "configs" / "engine.yaml"
PARITY = ROOT / "reports" / "engine" / "onnx_parity.json"

ROLES: dict[str, dict[str, str]] = {
    "detector_v3_960.onnx": {
        "role": "detector",
        "source": "models/trained/v3_960_best.pt exported one-to-many (not end2end); engine decodes + NMS",
        "notes": "Input RGB float32 [1,3,960,960] /255 letterboxed with gray 114; output [1,6,18900] = cx,cy,w,h,score_display,score_serial in 960-letterbox pixels.",
        "license": "AGPL-3.0 (Ultralytics YOLO26n base; fine-tuned on gas-meter boxes)",
    },
    "orientation_4class.onnx": {
        "role": "orientation",
        "source": "models/trained/orientation_4class.pt (scripts/train_orientation.py)",
        "notes": "Input RGB float32 [1,3,256,256], aspect-preserving letterbox (gray 114), (x/255-0.5)/0.5; output logits [1,4] for clockwise rotation classes 0/90/180/270, temperature metadata for calibrated softmax. Runtime adds 4-rotation TTA and independent evidence fusion with ambiguity flag; correction rotates CCW by k*90.",
        "license": "project-trained",
    },
    "ppocr_v5_det_mobile.onnx": {
        "role": "ocr_det",
        "source": "PaddleOCR PP-OCRv5 mobile detector via RapidOCR model package",
        "notes": "Only used by the optional det+rec display fallback (last resort); dynamic HxW.",
        "license": "Apache-2.0 (PaddlePaddle/PaddleOCR)",
    },
    "ppocr_v5_en_rec_mobile.onnx": {
        "role": "ocr_rec",
        "source": "PaddleOCR PP-OCRv5 mobile English recognizer via RapidOCR model package",
        "notes": "Single-line recognizer used for serial crops, mechanical display slots and line fallback.",
        "license": "Apache-2.0 (PaddlePaddle/PaddleOCR)",
    },
    "ppocr_cls_mobile.onnx": {
        "role": "ocr_cls",
        "source": "PaddleOCR text-line orientation classifier via RapidOCR model package",
        "notes": "PaddleOCR text-line 0/180 orientation classifier (input dynamic 3x?x?); used only as an orientation evidence cue on upscaled display crops (>= ~50 px high) when the 4-way classifier/TTA is undecided.",
        "license": "Apache-2.0 (PaddlePaddle/PaddleOCR)",
    },
    "slot_digit_cnn.onnx": {
        "role": "slot_cnn",
        "source": "models/trained/slot_digit_cnn.pt (scripts/train_slot_classifier.py)",
        "notes": "Multi-head per-wheel CNN: input float32 [N,1,48,40], grayscale/255 then (x-mean)/(std+0.06) clipped [-4,4]; outputs state [N,3] (aligned/transition/unreadable), digit [N,10], pair [N,10] (lower digit of transition d->d+1). Per-head temperature metadata for calibration. Primary mechanical display reader; PP-OCR verifies.",
        "license": "project-trained",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_spec(t: Any) -> dict[str, Any]:
    tt = t.type.tensor_type
    dims = []
    for d in tt.shape.dim:
        dims.append(int(d.dim_value) if d.dim_value else (d.dim_param or "?"))
    return {"name": t.name, "dtype": helper.printable_type(t.type), "shape": dims}


def model_info(path: Path) -> dict[str, Any]:
    m = onnx.load(str(path))
    onnx.checker.check_model(m)
    meta = {p.key: p.value for p in m.metadata_props}
    info: dict[str, Any] = {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "inputs": [tensor_spec(i) for i in m.graph.input],
        "outputs": [tensor_spec(o) for o in m.graph.output],
        "opset": sorted({f"{x.domain or 'ai.onnx'}:{x.version}" for x in m.opset_import}),
        "ir_version": int(m.ir_version),
        "onnx_checker": "pass",
        "metadata": meta,
        **ROLES.get(path.name, {"role": "unknown", "source": "unknown"}),
    }
    return info


def build() -> dict[str, Any]:
    models = []
    for p in sorted(ASSETS.glob("*.onnx")):
        models.append(model_info(p))
    parity = None
    if PARITY.exists():
        pj = json.loads(PARITY.read_text())
        parity = {
            "report": str(PARITY.relative_to(ROOT)),
            "all_pass": pj.get("all_pass"),
            "detector": {k: pj.get("detector", {}).get(k) for k in ("raw_max_abs_diff", "min_box_iou", "max_conf_diff", "pass")},
            "orientation": {k: pj.get("orientation", {}).get(k) for k in ("max_abs_diff", "argmax_match", "pass")},
            "slot_cnn": {k: (pj.get("slot_cnn") or {}).get(k) for k in ("max_abs_diff", "argmax_match", "pass")} if pj.get("slot_cnn") else None,
        }
    doc = {
        "schema_version": "1.0",
        "engine_version": "1.0.0",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "assets_dir": "assets/engine/v1",
        "config": {"file": "configs/engine.yaml", "sha256": sha256(CONFIG)},
        "total_model_bytes": sum(m["bytes"] for m in models),
        "models": models,
        "parity": parity,
        "runtime": {
            "runtime": "ONNX Runtime (CPU)",
            "mobile_target": "ONNX Runtime Mobile / ORT Android+iOS with OpenCV; no Python/PaddlePaddle",
            "note": "Opset 20 (detector) needs a recent ORT build; validate target ORT version against detector op set before shipping.",
        },
        "limits_for_mobile_handoff": [
            "Reference implementation is Python; preprocessing, letterbox/decode/NMS, crop geometry, orientation rotation and validation are pure OpenCV/numpy and map 1:1 to C++/Kotlin/Swift.",
            "Runtime validation in this repo is CPU x86_64; on-device latency/NNAPI/CoreML profiling is pending real target hardware.",
            "OCR quality for mechanical displays is limited by PP-OCR and red-wheel readability; the engine is conservative and marks uncertain reads low_confidence rather than ok.",
        ],
    }
    return doc


def verify() -> int:
    if not MANIFEST.exists():
        print("manifest missing:", MANIFEST)
        return 1
    doc = json.loads(MANIFEST.read_text())
    ok = True
    cfg_sha = sha256(CONFIG)
    if doc.get("config", {}).get("sha256") != cfg_sha:
        print(f"config hash mismatch: manifest={doc.get('config', {}).get('sha256')} current={cfg_sha}")
        ok = False
    listed = set()
    for m in doc.get("models", []):
        p = ASSETS / m["file"]
        listed.add(m["file"])
        if not p.exists():
            print("missing model:", m["file"])
            ok = False
            continue
        actual = sha256(p)
        if actual != m["sha256"]:
            print(f"hash mismatch {m['file']}: manifest={m['sha256'][:12]} actual={actual[:12]}")
            ok = False
        if p.stat().st_size != m["bytes"]:
            print(f"size mismatch {m['file']}")
            ok = False
    extra = sorted(x.name for x in ASSETS.glob("*.onnx") if x.name not in listed)
    if extra:
        print("unlisted onnx files:", extra)
        ok = False
    print("manifest check:", "OK" if ok else "FAILED", f"({len(doc.get('models', []))} models)")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify assets against existing manifest")
    args = ap.parse_args()
    if args.check:
        return verify()
    doc = build()
    # Preserve created_at if only hashes/metadata refreshed? Regenerate timestamp is fine.
    MANIFEST.write_text(json.dumps(doc, indent=2))
    print(f"wrote {MANIFEST}: {len(doc['models'])} models, {doc['total_model_bytes']} bytes")
    for m in doc["models"]:
        print(f"  {m['file']:34s} {m['bytes']:>9d} B  {m['sha256'][:12]}  opset={m['opset']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
