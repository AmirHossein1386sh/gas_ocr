#!/usr/bin/env python3
"""Run a trained checkpoint on the test split and build prediction contact sheets."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
TEST_IMAGES = ROOT / "data" / "processed" / "gas_meter_det" / "images" / "test"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="models/trained/baseline_640_best.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", default="0")
    p.add_argument("--run-name", default=None)
    p.add_argument("--images", default=None, help="test images directory (default: v2 unified test)")
    p.add_argument("--out", default="reports")
    return p.parse_args()


def contact_sheet(image_paths: list[Path], out_path: Path, cols: int = 3, tile: int = 420) -> None:
    tiles = []
    for p in image_paths:
        im = Image.open(p).convert("RGB")
        im.thumbnail((tile, tile))
        canvas = Image.new("RGB", (tile, tile), "white")
        canvas.paste(im, ((tile - im.width) // 2, (tile - im.height) // 2))
        tiles.append(canvas)
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * tile, (i // cols) * tile))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=88)
    print(f"contact sheet -> {out_path}")


def main() -> None:
    args = parse_args()
    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = ROOT / weights
    run_name = args.run_name or weights.stem.replace("_best", "")
    test_images = Path(args.images) if args.images else TEST_IMAGES
    if not test_images.is_absolute():
        test_images = ROOT / test_images
    out_dir = ROOT / args.out
    charts = out_dir / "charts"
    charts.mkdir(parents=True, exist_ok=True)

    for head, end2end in (("one2many", False), ("e2e", True)):
        # Fresh model per head: a cached predictor would keep the first head's setting.
        model = YOLO(str(weights))
        name = f"{run_name}_test_{head}"
        proj = ROOT / "runs" / "predict"
        model.predict(
            source=str(test_images),
            imgsz=args.imgsz,
            conf=args.conf,
            device=args.device,
            end2end=end2end,
            save=True,
            project=str(proj),
            name=name,
            exist_ok=True,
            line_width=2,
            show_labels=True,
            show_conf=True,
            verbose=False,
        )
        pred_dir = proj / name
        imgs = sorted(pred_dir.glob("*.jpg")) + sorted(pred_dir.glob("*.png"))
        # Pick a deterministic spread across the test set.
        if len(imgs) > 9:
            step = max(1, len(imgs) // 9)
            imgs = imgs[::step][:9]
        contact_sheet(imgs, charts / f"predictions_{head}.jpg")


if __name__ == "__main__":
    main()
