#!/usr/bin/env python3
"""Export a trained checkpoint for mobile deployment (ONNX / TFLite / TorchScript).

Examples:
    python scripts/export.py --weights models/trained/baseline_640_best.pt --format onnx
    python scripts/export.py --weights models/trained/baseline_640_best.pt --format onnx --end2end
    python scripts/export.py --weights models/trained/baseline_640_best.pt --format tflite --int8
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="models/trained/baseline_640_best.pt")
    p.add_argument("--format", default="onnx", choices=["onnx", "tflite", "torchscript", "openvino", "coreml"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--end2end", action="store_true", help="export the NMS-free one-to-one head")
    p.add_argument("--half", action="store_true")
    p.add_argument("--int8", action="store_true")
    p.add_argument("--out", default="models/exported")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = ROOT / weights
    model = YOLO(str(weights))
    exported = model.export(
        format=args.format,
        imgsz=args.imgsz,
        end2end=args.end2end,
        half=args.half,
        int8=args.int8,
    )
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    src = Path(exported)
    suffix = ""
    if args.end2end:
        suffix += "_e2e"
    if args.int8:
        suffix += "_int8"
    elif args.half:
        suffix += "_fp16"
    dst = out_dir / f"{src.stem}{suffix}{src.suffix}"
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    print(f"Exported -> {dst}")


if __name__ == "__main__":
    main()
