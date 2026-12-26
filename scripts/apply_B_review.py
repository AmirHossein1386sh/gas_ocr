#!/usr/bin/env python3
"""Build dataset v2: source A (clean) + source B with reviewed/corrected labels.

Inputs:
    data/labeling/B/prelabels.json  (from scripts/prelabel_B.py)
    data/labeling/B/review.json     (from scripts/review_labels.py)

Rules:
    - reviewed B image (status approved/corrected) -> use review boxes
    - train + bucket auto (unreviewed)              -> use teacher candidate boxes
    - train + bucket review (unreviewed)            -> skipped (or error without --skip-unreviewed-train)
    - val/test B (unreviewed)                      -> hard error (evaluation must be human verified)

Output: data/processed/gas_meter_det_v2/
"""

from __future__ import annotations

import argparse
import collections
import json
import shutil
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "processed" / "gas_meter_det"
OUT = ROOT / "data" / "processed" / "gas_meter_det_v2"
CLASS_NAMES = ["display", "serial"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--prelabels", default="data/labeling/B/prelabels.json")
    p.add_argument("--review", default="data/labeling/B/review.json")
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--skip-unreviewed-train", action="store_true",
                   help="skip flagged train B images that have not been reviewed")
    return p.parse_args()


def iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def box_stats(boxes: list, key) -> dict:
    stats = {}
    for cls, name in enumerate(CLASS_NAMES):
        areas, overlaps = [], []
        for boxes_one in boxes:
            sel = [b for b in boxes_one if b[0] == cls]
            for b in sel:
                areas.append((b[3] - b[1]) * (b[4] - b[2]) * 100.0)
            d = [b for b in boxes_one if b[0] == 0]
            s = [b for b in boxes_one if b[0] == 1]
            if d and s:
                overlaps.append(iou(d[0][1:], s[0][1:]))
        stats[name] = {
            "instances": len(areas),
            "median_area_pct": round(float(np.median(areas)), 2) if areas else None,
            "gt15pct_share": round(float(np.mean(np.array(areas) > 15) * 100), 1) if areas else None,
            "overlap_iou_gt_0.3_share": round(float(np.mean(np.array(overlaps) > 0.3) * 100), 1) if overlaps else None,
        }
    return stats


def main() -> None:
    args = parse_args()
    prelabels_path = ROOT / args.prelabels
    review_path = ROOT / args.review
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out

    pre = json.loads(prelabels_path.read_text())
    review = json.loads(review_path.read_text()) if review_path.exists() else {}
    meta = json.loads((SRC / "metadata.json").read_text())

    missing_eval, missing_train, skipped_train = [], [], []
    b_final: dict[str, list] = {}
    b_origin: dict[str, str] = {}
    for info in pre["images"]:
        file, split, bucket = info["file"], info["split"], info["bucket"]
        rev = review.get(file)
        reviewed = bool(rev) and rev.get("status") in ("approved", "corrected")
        if reviewed:
            final = rev["boxes"]
            origin = rev["status"]
        elif bucket == "auto" and split == "train":
            final = [[b["cls"], *b["xyxy"]] for b in info["candidate_boxes"]]
            origin = "auto_candidate"
        elif split == "train":
            missing_train.append(file)
            if args.skip_unreviewed_train:
                skipped_train.append(file)
                continue
            raise SystemExit(
                f"{len(missing_train)} flagged train B images are not reviewed yet; "
                "review them or pass --skip-unreviewed-train"
            )
        else:
            missing_eval.append(file)
            raise SystemExit(f"{len(missing_eval)} val/test B images are not reviewed yet (first: {missing_eval[:5]})")
        b_final[file] = final
        b_origin[file] = origin
    if missing_eval:
        raise SystemExit(f"{len(missing_eval)} val/test B images are not reviewed yet")

    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)

    new_meta = []
    instances = collections.defaultdict(collections.Counter)
    origin_counts = collections.Counter()
    for m in meta:
        split, file = m["split"], m["file"]
        stem = Path(file).stem
        if m["source"] == "A":
            (out / "images" / split / file).symlink_to(SRC / "images" / split / file)
            (out / "labels" / split / f"{stem}.txt").symlink_to(SRC / "labels" / split / f"{stem}.txt")
            new_meta.append(m)
            for line in (SRC / "labels" / split / f"{stem}.txt").read_text().splitlines():
                p = line.split()
                if len(p) >= 5:
                    instances[split][CLASS_NAMES[int(float(p[0]))]] += 1
            continue

        if file not in b_final:
            continue  # skipped unreviewed train B
        (out / "images" / split / file).symlink_to(SRC / "images" / split / file)
        rows = []
        with (out / "labels" / split / f"{stem}.txt").open("w") as f:
            for b in b_final[file]:
                cls = int(b[0])
                x1, y1, x2, y2 = (float(v) for v in b[1:])
                x1, x2 = sorted((min(1.0, max(0.0, x1)), min(1.0, max(0.0, x2))))
                y1, y2 = sorted((min(1.0, max(0.0, y1)), min(1.0, max(0.0, y2))))
                w, h = x2 - x1, y2 - y1
                if w < 1e-4 or h < 1e-4:
                    continue
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                f.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
                rows.append([cls, x1, y1, x2, y2])
                instances[split][CLASS_NAMES[cls]] += 1
        origin_counts[(split, b_origin[file])] += 1
        nm = dict(m)
        nm["label_source"] = b_origin[file]
        nm["classes"] = sorted({CLASS_NAMES[int(r[0])] for r in rows})
        new_meta.append(nm)

    (out / "metadata.json").write_text(json.dumps(new_meta, indent=2))
    (out / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(out),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "nc": len(CLASS_NAMES),
                "names": {i: n for i, n in enumerate(CLASS_NAMES)},
            },
            sort_keys=False,
        )
    )

    # --- quality report ---
    old_all = [[b[:] for b in info["old_boxes"]] for info in pre["images"]]
    new_all = [b_final[info["file"]] for info in pre["images"] if info["file"] in b_final]
    # Per-split new stats only for included B images
    per_split_new = {}
    for split in ("train", "val", "test"):
        boxes_split = []
        for info in pre["images"]:
            if info["split"] == split and info["file"] in b_final:
                boxes_split.append([[b[0], *b[1:5]] if len(b) == 5 and isinstance(b[1], (int, float)) else b
                                    for b in b_final[info["file"]]])
        per_split_new[split] = box_stats(boxes_split, None)
    report = {
        "teacher": pre.get("teacher"),
        "n_B_total": len(pre["images"]),
        "n_B_included": len(b_final),
        "n_B_skipped_unreviewed_train": len(skipped_train),
        "origins": {f"{k[0]}:{k[1]}": v for k, v in sorted(origin_counts.items())},
        "review_status": dict(collections.Counter(
            (review.get(f) or {}).get("status", "unreviewed") for f in b_final)),
        "B_old_labels": box_stats(old_all[: len(new_all)] if len(old_all) == len(new_all) else old_all, None),
        "B_new_labels_all_included": box_stats(new_all, None),
        "B_new_by_split": per_split_new,
        "instances_by_split": {s: dict(c) for s, c in instances.items()},
    }
    (out / "label_report.json").write_text(json.dumps(report, indent=2))

    print("=== dataset v2 ===")
    for split in ("train", "val", "test"):
        n_a = sum(1 for m in new_meta if m["split"] == split and m["source"] == "A")
        n_b = sum(1 for m in new_meta if m["split"] == split and m["source"] == "B")
        print(f"{split:5s}: {n_a + n_b:3d} images (A {n_a}, B {n_b}) | instances {dict(instances[split])}")
    print("origins:", report["origins"])
    print("review status:", report["review_status"])
    print("skipped unreviewed train:", len(skipped_train))
    print("B old labels:", json.dumps(report["B_old_labels"]))
    print("B new labels:", json.dumps(report["B_new_labels_all_included"]))
    print("data.yaml ->", out / "data.yaml")
    print("report ->", out / "label_report.json")


if __name__ == "__main__":
    main()
