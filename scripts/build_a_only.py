#!/usr/bin/env python3
"""Build a clean A-only dataset view (symlinks) from the unified dataset.

Source A is the manually annotated dataset with tight boxes. This view is used
to train a clean teacher model (control experiment + pre-labeling source B).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "processed" / "gas_meter_det"
OUT = ROOT / "data" / "processed" / "gas_meter_det_A"
CLASS_NAMES = ["display", "serial"]


def main() -> None:
    meta = json.loads((SRC / "metadata.json").read_text())
    meta_a = [m for m in meta if m["source"] == "A"]
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)

    for m in meta_a:
        split = m["split"]
        stem = Path(m["file"]).stem
        (OUT / "images" / split / m["file"]).symlink_to(SRC / "images" / split / m["file"])
        (OUT / "labels" / split / f"{stem}.txt").symlink_to(SRC / "labels" / split / f"{stem}.txt")

    (OUT / "metadata.json").write_text(json.dumps(meta_a, indent=2))
    (OUT / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(OUT),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "nc": len(CLASS_NAMES),
                "names": {i: n for i, n in enumerate(CLASS_NAMES)},
            },
            sort_keys=False,
        )
    )
    for split in ("train", "val", "test"):
        n = sum(1 for m in meta_a if m["split"] == split)
        print(f"A {split}: {n} images")
    print(f"data.yaml -> {OUT / 'data.yaml'}")


if __name__ == "__main__":
    main()
