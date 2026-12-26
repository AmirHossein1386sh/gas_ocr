#!/usr/bin/env python3
"""Build the unified 2-class gas-meter detection dataset from the Roboflow zips.

Sources
-------
A) Gas meter recognition.v3i.yolo26.zip
   0 GasMeter      -> 0 display   (box is the reading window)
   1 SerialNumber  -> 1 serial
B) Gas Meter.v2-roboflow-instant-1--eval-.yolo26.zip
   0 Readings      -> dropped (only 2 instances)
   1 gas_meter     -> dropped (whole meter body; source A has no such labels)
   2 meter_display -> 0 display
   3 serial_number -> 1 serial

The original Roboflow train/valid/test splits are kept. Near-duplicate images
(dHash Hamming <= 6) that span different splits are collapsed into one split so
validation/test are not contaminated.
"""

from __future__ import annotations

import collections
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "gas_meter_det"
CLASS_NAMES = ["display", "serial"]

SOURCES = [
    {
        "key": "A",
        "zip": ROOT / "dataset" / "Gas meter recognition.v3i.yolo26.zip",
        "mapping": {0: 0, 1: 1},
    },
    {
        "key": "B",
        "zip": ROOT / "dataset" / "Gas Meter.v2-roboflow-instant-1--eval-.yolo26.zip",
        "mapping": {2: 0, 3: 1},
    },
]

SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "test": "test"}
SPLIT_PRIORITY = {"train": 0, "val": 1, "test": 2}
NEAR_DUP_HAMMING = 6


def dhash(im: Image.Image, size: int = 8) -> np.ndarray:
    g = np.asarray(im.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


def read_source(spec: dict) -> list[dict]:
    zf = zipfile.ZipFile(spec["zip"])
    names = zf.namelist()
    images = {
        n.rsplit(".", 1)[0]: n
        for n in names
        if n.lower().endswith((".jpg", ".jpeg", ".png")) and "/images/" in f"/{n.lower()}"
    }
    label_names = set(n for n in names if n.lower().endswith(".txt") and "/labels/" in f"/{n.lower()}")

    items = []
    dropped_empty = 0
    dropped_rows = collections.Counter()
    for base, img_path in sorted(images.items()):
        parts = base.split("/")
        split = SPLIT_ALIASES.get(parts[0].lower())
        if split is None:
            continue
        label_path = base.replace("/images/", "/labels/") + ".txt"
        rows = []
        if label_path in label_names:
            for line in zf.read(label_path).decode("utf-8", "replace").splitlines():
                p = line.split()
                if len(p) < 5:
                    continue
                old_cls = int(float(p[0]))
                if old_cls not in spec["mapping"]:
                    dropped_rows[old_cls] += 1
                    continue
                x, y, w, h = (float(v) for v in p[1:5])
                rows.append((spec["mapping"][old_cls], x, y, w, h))
        if not rows:
            dropped_empty += 1
            continue
        raw = zf.read(img_path)
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        items.append(
            {
                "source": spec["key"],
                "split": split,
                "orig_name": Path(img_path).name,
                "raw": raw,
                "rows": rows,
                "md5": hashlib.md5(raw).hexdigest(),
                "dhash": dhash(im),
            }
        )
    print(
        f"[{spec['key']}] kept {len(items)} images, dropped {dropped_empty} without target labels, "
        f"dropped label rows by class: {dict(dropped_rows)}"
    )
    return items


def resolve_leakage(items: list[dict]) -> tuple[list[dict], list[dict]]:
    """Collapse near-duplicate clusters that span splits into a single split."""
    n = len(items)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    hashes = np.stack([it["dhash"] for it in items]).astype(np.uint8)
    for i in range(n):
        for j in range(i + 1, n):
            if int((hashes[i] != hashes[j]).sum()) <= NEAR_DUP_HAMMING:
                union(i, j)

    clusters = collections.defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(i)

    keep = [True] * n
    fixes = []
    for members in clusters.values():
        if len(members) < 2:
            continue
        splits = collections.Counter(items[i]["split"] for i in members)
        if len(splits) == 1:
            continue
        target = sorted(splits, key=lambda s: (-splits[s], SPLIT_PRIORITY[s]))[0]
        for i in members:
            if items[i]["split"] != target:
                keep[i] = False
                fixes.append(
                    {
                        "file": f"{items[i]['source']}_{items[i]['orig_name']}",
                        "from": items[i]["split"],
                        "to": target,
                        "reason": "near-duplicate of image kept in target split",
                    }
                )
    kept = [it for it, k in zip(items, keep) if k]
    return kept, fixes


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)

    items: list[dict] = []
    for spec in SOURCES:
        items.extend(read_source(spec))

    items, fixes = resolve_leakage(items)

    metadata = []
    stats = collections.defaultdict(collections.Counter)
    for it in items:
        split = it["split"]
        stem = f"{it['source']}_{Path(it['orig_name']).stem}"
        img_out = OUT / "images" / split / f"{stem}{Path(it['orig_name']).suffix.lower()}"
        lab_out = OUT / "labels" / split / f"{stem}.txt"
        img_out.write_bytes(it["raw"])
        with lab_out.open("w") as f:
            for cls, x, y, w, h in it["rows"]:
                f.write(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
        for cls, *_ in it["rows"]:
            stats[split][CLASS_NAMES[cls]] += 1
        metadata.append(
            {
                "file": img_out.name,
                "split": split,
                "source": it["source"],
                "classes": sorted({CLASS_NAMES[c] for c, *_ in it["rows"]}),
            }
        )

    data_yaml = {
        "path": str(OUT),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": {i: n for i, n in enumerate(CLASS_NAMES)},
    }
    (OUT / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print("\n=== Unified dataset ===")
    for split in ("train", "val", "test"):
        n_img = len(list((OUT / "images" / split).glob("*")))
        src = collections.Counter(m["source"] for m in metadata if m["split"] == split)
        print(f"{split:5s}: {n_img:3d} images | instances {dict(stats[split])} | sources {dict(src)}")
    print(f"leakage fixes: {len(fixes)}")
    for f in fixes:
        print("  ", f)
    print(f"data.yaml -> {OUT / 'data.yaml'}")


if __name__ == "__main__":
    main()
