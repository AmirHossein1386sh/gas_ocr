#!/usr/bin/env python3
"""Fine-tune YOLO26n from a YAML config and archive the resulting weights.

Usage:
    python scripts/train.py --config configs/train_baseline.yaml
    python scripts/train.py --config configs/train_baseline.yaml --imgsz 960 --batch 8 --name imgsz960
    python scripts/train.py --config configs/train_baseline.yaml --resume
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/train_baseline.yaml")
    p.add_argument("--model")
    p.add_argument("--data")
    p.add_argument("--epochs", type=int)
    p.add_argument("--imgsz", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--device")
    p.add_argument("--name")
    p.add_argument("--freeze", type=int)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = (ROOT / args.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text())

    for key in ("model", "data"):
        val = getattr(args, key)
        if val:
            cfg[key] = val
    for key in ("epochs", "imgsz", "batch", "device", "name"):
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val
    if args.freeze is not None:
        cfg["freeze"] = args.freeze

    # Resolve relative paths against the project root so the script works from anywhere.
    for key in ("model", "data"):
        p = Path(cfg[key])
        if not p.is_absolute():
            cfg[key] = str(ROOT / p)

    project = Path(cfg.get("project", "runs/detect"))
    if not project.is_absolute():
        project = ROOT / project
    cfg["project"] = str(project)
    run_dir = project / cfg["name"]

    if args.resume:
        last = run_dir / "weights" / "last.pt"
        if not last.exists():
            raise FileNotFoundError(f"No checkpoint to resume: {last}")
        print(f"Resuming from {last}")
        YOLO(str(last)).train(resume=True)
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "train_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        print("Training config:")
        print(yaml.safe_dump(cfg, sort_keys=False))
        model = YOLO(cfg.pop("model"))
        model.train(**cfg)

    best = run_dir / "weights" / "best.pt"
    last = run_dir / "weights" / "last.pt"
    out_dir = ROOT / "models" / "trained"
    out_dir.mkdir(parents=True, exist_ok=True)
    if best.exists():
        shutil.copy2(best, out_dir / f"{cfg['name']}_best.pt")
        print(f"Archived best weights -> {out_dir / f'{cfg['name']}_best.pt'}")
    if last.exists():
        shutil.copy2(last, out_dir / f"{cfg['name']}_last.pt")
        print(f"Archived last weights -> {out_dir / f'{cfg['name']}_last.pt'}")


if __name__ == "__main__":
    main()
