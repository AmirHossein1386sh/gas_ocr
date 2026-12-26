#!/usr/bin/env python3
"""Build dataset v3 = dataset v2 (A + corrected B) + reviewed `example/` photos.

Inputs:
    data/processed/gas_meter_det_v2/{images,labels,metadata.json,data.yaml}
    data/labeling/example/prelabels.json + review.json  (human-reviewed boxes)
    example/*.jpg

Rules:
    - exact duplicate example photos (same MD5, e.g. "name(1).jpg") are collapsed to
      one canonical file, so the same photo never spans train/val/test.
    - non-empty unique examples are split 80/10/10 (train/val/test), stratified by
      box combination (display+serial vs display-only), seed 42.
    - unique examples with no boxes at all are kept as background negatives in train.
    - images are symlinked, example labels are written as YOLO xywh.

Output: data/processed/gas_meter_det_v3/
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import shutil
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "data" / "processed" / "gas_meter_det_v2"
EX_SRC = ROOT / "example"
EX_LABEL = ROOT / "data" / "labeling" / "example"
OUT = ROOT / "data" / "processed" / "gas_meter_det_v3"
CLASS_NAMES = ["display", "serial"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-frac", type=float, default=0.10)
    p.add_argument("--test-frac", type=float, default=0.10)
    p.add_argument("--out", default=str(OUT))
    return p.parse_args()


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clip_box(b) -> list[float] | None:
    cls = int(b[0])
    x1, x2 = sorted((min(1.0, max(0.0, float(b[1]))), min(1.0, max(0.0, float(b[3])))))
    y1, y2 = sorted((min(1.0, max(0.0, float(b[2]))), min(1.0, max(0.0, float(b[4])))))
    if x2 - x1 < 1e-4 or y2 - y1 < 1e-4:
        return None
    return [cls, x1, y1, x2, y2]


def write_yolo_label(path: Path, boxes: list[list[float]]) -> list[list[float]]:
    rows = []
    for b in sorted(boxes, key=lambda b: (b[0], b[1], b[2])):
        cls, x1, y1, x2, y2 = b
        w, h = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        rows.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    path.write_text("\n".join(rows) + ("\n" if rows else ""))
    return sorted(boxes, key=lambda b: (b[0], b[1], b[2]))


def split_group(names: list[str], key: str, val_frac: float, test_frac: float, rng: random.Random) -> dict[str, list[str]]:
    names = sorted(names)
    rng.shuffle(names)
    n = len(names)
    n_val = max(1, round(n * val_frac)) if n >= 5 else 0
    n_test = max(1, round(n * test_frac)) if n >= 5 else 0
    return {
        "test": names[:n_test],
        "val": names[n_test:n_test + n_val],
        "train": names[n_test + n_val:],
    }


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    rng = random.Random(args.seed)

    review = json.loads((EX_LABEL / "review.json").read_text())
    prelabels = json.loads((EX_LABEL / "prelabels.json").read_text())
    pre_files = [x["file"] for x in prelabels["images"]]
    missing = [f for f in pre_files if review.get(f, {}).get("status") not in ("approved", "corrected")]
    if missing:
        raise SystemExit(f"{len(missing)} example images are not reviewed yet (first: {missing[:5]})")

    # ---- exact duplicate collapsing ----
    by_hash: dict[str, list[str]] = collections.defaultdict(list)
    for name in sorted(pre_files):
        by_hash[md5(EX_SRC / name)].append(name)
    canonical: list[str] = []
    duplicates: list[dict] = []
    for h, names in by_hash.items():
        # prefer the plain name without "(1)"/"(2)" suffix
        keep = sorted(names, key=lambda n: ("(" in n, len(n), n))[0]
        canonical.append(keep)
        if len(names) > 1:
            duplicates.append({"kept": keep, "skipped": [n for n in names if n != keep]})

    boxes_by_file: dict[str, list[list[float]]] = {}
    for f in canonical:
        bs = [cb for cb in (clip_box(b) for b in review[f]["boxes"]) if cb is not None]
        boxes_by_file[f] = bs

    with_boxes = [f for f in canonical if boxes_by_file[f]]
    empty = [f for f in canonical if not boxes_by_file[f]]

    # ---- stratified split by (has_display, has_serial) ----
    groups: dict[tuple[int, int], list[str]] = collections.defaultdict(list)
    for f in with_boxes:
        has_d = any(b[0] == 0 for b in boxes_by_file[f])
        has_s = any(b[0] == 1 for b in boxes_by_file[f])
        groups[(int(has_d), int(has_s))].append(f)
    split_of: dict[str, str] = {}
    for key, names in sorted(groups.items()):
        parts = split_group(names, str(key), args.val_frac, args.test_frac, rng)
        for sp, fl in parts.items():
            for f in fl:
                split_of[f] = sp
    for f in empty:
        split_of[f] = "train"  # background negatives only in train

    # ---- create dataset tree ----
    if out.exists():
        shutil.rmtree(out)
    for sp in ("train", "val", "test"):
        (out / "images" / sp).mkdir(parents=True)
        (out / "labels" / sp).mkdir(parents=True)

    v2_meta = json.loads((V2 / "metadata.json").read_text())
    new_meta = []
    instances = collections.defaultdict(collections.Counter)
    # v2 (A + corrected B): symlink existing images/labels
    for m in v2_meta:
        sp, f = m["split"], m["file"]
        stem = Path(f).stem
        (out / "images" / sp / f).symlink_to(V2 / "images" / sp / f)
        (out / "labels" / sp / f"{stem}.txt").symlink_to(V2 / "labels" / sp / f"{stem}.txt")
        new_meta.append(dict(m))
        for line in (V2 / "labels" / sp / f"{stem}.txt").read_text().splitlines():
            p = line.split()
            if len(p) >= 5:
                instances[sp][CLASS_NAMES[int(float(p[0]))]] += 1

    # examples: symlink images, write labels
    ex_instances = collections.Counter()
    for f in canonical:
        sp = split_of[f]
        (out / "images" / sp / f).symlink_to(EX_SRC / f)
        clean = write_yolo_label(out / "labels" / sp / f"{Path(f).stem}.txt", boxes_by_file[f])
        classes = sorted({CLASS_NAMES[b[0]] for b in clean})
        for c, _ in collections.Counter(int(b[0]) for b in clean).items():
            instances[sp][CLASS_NAMES[c]] += 1
            ex_instances[CLASS_NAMES[c]] += 1
        new_meta.append({
            "file": f,
            "split": sp,
            "source": "E",
            "classes": classes,
            "label_source": review[f]["status"],
        })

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

    # ---- report ----
    def ex_stats(files: list[str]) -> dict:
        st = {}
        for cls, name in enumerate(CLASS_NAMES):
            areas, counts = [], []
            ndis = nser = 0
            for f in files:
                bs = boxes_by_file[f]
                sel = [b for b in bs if b[0] == cls]
                if any(b[0] == 0 for b in bs):
                    ndis += 1
                if any(b[0] == 1 for b in bs):
                    nser += 1
                counts.append(len(sel))
                for b in sel:
                    areas.append((b[3] - b[1]) * (b[4] - b[2]) * 100.0)
            a = np.array(areas) if areas else np.array([0.0])
            st[name] = {
                "instances": int(sum(counts)),
                "images_with_class": ndis if cls == 0 else nser,
                "median_area_pct": round(float(np.median(a)), 2),
                "p90_area_pct": round(float(np.percentile(a, 90)), 2),
            }
        return st

    report = {
        "source_E_raw": len(pre_files),
        "source_E_unique": len(canonical),
        "duplicate_groups": len(duplicates),
        "duplicate_copies_skipped": sum(len(d["skipped"]) for d in duplicates),
        "duplicates": duplicates,
        "split_counts_E": {sp: sum(1 for f in canonical if split_of[f] == sp) for sp in ("train", "val", "test")},
        "box_combos_E": {
            f"{k[0]}{k[1]}": len(v) for k, v in sorted(groups.items())
        },
        "empty_background_E": len(empty),
        "E_instances": dict(ex_instances),
        "E_stats": ex_stats(canonical),
        "E_stats_by_split": {
            sp: ex_stats([f for f in canonical if split_of[f] == sp]) for sp in ("train", "val", "test")
        },
        "split_counts_total": {
            sp: sum(1 for m in new_meta if m["split"] == sp) for sp in ("train", "val", "test")
        },
        "source_by_split": {
            sp: dict(collections.Counter(m["source"] for m in new_meta if m["split"] == sp))
            for sp in ("train", "val", "test")
        },
        "instances_by_split": {sp: dict(instances[sp]) for sp in ("train", "val", "test")},
        "seed": args.seed,
    }
    (out / "label_report.json").write_text(json.dumps(report, indent=2))

    print("=== dataset v3 (v2 + example) ===")
    for sp in ("train", "val", "test"):
        src = report["source_by_split"][sp]
        print(f"{sp:5s}: {sum(src.values()):4d} images ({src}) | instances {dict(instances[sp])}")
    print(f"example raw {len(pre_files)} -> unique {len(canonical)} (skipped {report['duplicate_copies_skipped']} exact copies)")
    print(f"example split: {report['split_counts_E']} | empty background in train: {len(empty)}")
    print("example stats:", json.dumps(report["E_stats"]))
    print("data.yaml ->", out / "data.yaml")
    print("report ->", out / "label_report.json")


if __name__ == "__main__":
    main()
