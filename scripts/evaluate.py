#!/usr/bin/env python3
"""Evaluate a trained YOLO26n checkpoint on val/test, both heads and per source.

Outputs:
    reports/metrics.json
    runs/eval/<run>_<split>_<head>/...   (Ultralytics plots)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "gas_meter_det"
CLASS_NAMES = ["display", "serial"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="models/trained/baseline_640_best.pt")
    p.add_argument("--data", default=str(DATA_DIR / "data.yaml"))
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--split", default="test")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", default="0")
    p.add_argument("--run-name", default=None)
    p.add_argument("--out", default="reports")
    return p.parse_args()


def box_metrics(metrics) -> dict:
    b = metrics.box
    return {
        "precision": float(b.mp),
        "recall": float(b.mr),
        "map50": float(b.map50),
        "map50_95": float(b.map),
        "per_class": {
            name: {
                "precision": float(b.p[i]),
                "recall": float(b.r[i]),
                "ap50": float(b.ap50[i]),
                "ap50_95": float(b.ap[i]),
            }
            for i, name in enumerate(CLASS_NAMES)
        },
    }


def run_val(model: YOLO, data: str, split: str, imgsz: int, device: str, project: Path, name: str, plots: bool = True, **kw):
    return model.val(
        data=data,
        split=split,
        imgsz=imgsz,
        batch=16,
        device=device,
        workers=8,
        project=str(project),
        name=name,
        exist_ok=True,
        plots=plots,
        verbose=False,
        **kw,
    )


def build_source_subsets(data_dir: Path, split: str) -> dict[str, Path]:
    meta = json.loads((data_dir / "metadata.json").read_text())
    out = {}
    sources = sorted({m["source"] for m in meta})
    for source in sources:
        sub = data_dir / "subsets" / f"{source}_{split}"
        if sub.exists():
            shutil.rmtree(sub)
        (sub / "images").mkdir(parents=True)
        (sub / "labels").mkdir(parents=True)
        n = 0
        for m in meta:
            if m["split"] != split or m["source"] != source:
                continue
            stem = Path(m["file"]).stem
            img = data_dir / "images" / split / m["file"]
            lab = data_dir / "labels" / split / f"{stem}.txt"
            (sub / "images" / m["file"]).symlink_to(img)
            (sub / "labels" / f"{stem}.txt").symlink_to(lab)
            n += 1
        (sub / "data.yaml").write_text(
            yaml.safe_dump(
                {
                    "path": str(sub),
                    "train": "images",
                    "val": "images",
                    "test": "images",
                    "nc": len(CLASS_NAMES),
                    "names": {i: n for i, n in enumerate(CLASS_NAMES)},
                },
                sort_keys=False,
            )
        )
        print(f"subset {source}_{split}: {n} images")
        out[source] = sub / "data.yaml"
    return out


def main() -> None:
    args = parse_args()
    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = ROOT / weights
    run_name = args.run_name or weights.stem.replace("_best", "")
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_project = ROOT / "runs" / "eval"

    model = YOLO(str(weights))
    results: dict = {
        "weights": str(weights),
        "imgsz": args.imgsz,
        "split": args.split,
        "conf_operational": args.conf,
        "heads": {},
        "per_source": {},
    }

    for head, end2end in (("one2many", False), ("e2e", True)):
        run = f"{run_name}_{args.split}_{head}"
        print(f"\n=== {head} (end2end={end2end}) on {args.split} ===")
        m = run_val(model, args.data, args.split, args.imgsz, args.device, eval_project, run, end2end=end2end)
        entry = {"end2end": end2end, "mAP": box_metrics(m)}
        # Operational P/R at the confidence threshold used in the mobile pipeline.
        m_op = run_val(
            model, args.data, args.split, args.imgsz, args.device, eval_project, f"{run}_conf{args.conf}",
            end2end=end2end, conf=args.conf, plots=False,
        )
        entry[f"at_conf_{args.conf}"] = box_metrics(m_op)
        results["heads"][head] = entry
        print(json.dumps(entry, indent=2))

    # Per-source breakdown (test split) with the default one-to-many head.
    data_dir = Path(args.data).resolve().parent
    subsets = build_source_subsets(data_dir, args.split)
    for source, yaml_path in subsets.items():
        run = f"{run_name}_{args.split}_source{source}"
        print(f"\n=== source {source} on {args.split} ===")
        m = run_val(model, str(yaml_path), "test", args.imgsz, args.device, eval_project, run, end2end=False)
        results["per_source"][source] = box_metrics(m)
        print(json.dumps(results["per_source"][source], indent=2))

    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved metrics -> {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
