#!/usr/bin/env python3
"""Extract mechanical wheel-slot crops from the v3 test split for human review.

Runs the current engine on every test image, takes each display's slot grid
and writes individual slot crops to data/gt/slot_crops/ plus the label queue
data/gt/slot_gt.json for scripts/review_engine_gt.py (port 8767).

Selection prioritises uncertain/transition/unreadable slots, then includes a
couple of aligned slots per image as negatives.  Existing human labels are
preserved when the script is re-run.

Usage:
    .venv/bin/python scripts/make_slot_review.py [--limit N] [--max-per-image 6]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gas_engine import MeterEngine  # noqa: E402

V3_TEST = ROOT / "data" / "processed" / "gas_meter_det_v3" / "images" / "test"
SPLIT = ROOT / "data" / "gt" / "test_split.json"
OUT_JSON = ROOT / "data" / "gt" / "slot_gt.json"
OUT_CROPS = ROOT / "data" / "gt" / "slot_crops"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-per-image", type=int, default=6)
    args = ap.parse_args()

    OUT_CROPS.mkdir(parents=True, exist_ok=True)
    files = sorted(json.loads(SPLIT.read_text()).keys()) if SPLIT.exists() else sorted(p.name for p in V3_TEST.glob("*.jpg"))
    if args.limit > 0:
        files = files[: args.limit]
    existing: dict[str, dict] = {}
    if OUT_JSON.exists():
        for it in json.loads(OUT_JSON.read_text()).get("items", []):
            existing[it["id"]] = it

    engine = MeterEngine()
    raw = engine.cfg.raw
    mech = raw.get("ocr", {}).get("display", {}).get("mechanical", {})
    n = int(mech.get("slots", 8))
    y0f, y1f = float(mech.get("y_start", 0.14)), float(mech.get("y_end", 0.86))
    width_frac = float(mech.get("slot_width_frac", 0.92))

    items: list[dict] = []
    for idx, f in enumerate(files):
        try:
            res = engine.analyze_path(V3_TEST / f)
        except Exception as e:  # noqa: BLE001
            print(f"skip {f}: {e}")
            continue
        tight = engine._last_debug.get("crops", {}).get("display_tight")
        if tight is None or not tight.size:
            continue
        disp = res.get("display", {})
        wheels = disp.get("wheels", []) or []
        grid = disp.get("slot_grid") or [0.08, 0.88]
        x_start, span = float(grid[0]), float(grid[1])
        h, w = tight.shape[:2]
        y0, y1 = max(0, int(round(y0f * h))), min(h, int(round(y1f * h)))
        pitch = span / float(n)
        sw = pitch * width_frac

        def crop_slot(i: int) -> np.ndarray | None:
            cx = x_start + pitch * (i + 0.5)
            sx1 = max(0, int(round((cx - sw / 2.0) * w)))
            sx2 = min(w, int(round((cx + sw / 2.0) * w)))
            if sx2 - sx1 < 3 or y1 - y0 < 4:
                return None
            return np.ascontiguousarray(tight[y0:y1, sx1:sx2])

        # rank slots: priority (non-aligned / uncertain) first
        cand: list[tuple[int, int]] = []
        for i in range(n):
            wr = wheels[i] if i < len(wheels) else {}
            resolved = wr.get("resolved", "missing")
            state = wr.get("state", "missing")
            conf = float(wr.get("conf", 0.0))
            priority = 0 if (state in ("transition", "unreadable", "uncertain") or resolved != "aligned" or conf < 0.90) else 1
            cand.append((priority, i))
        cand.sort()
        selected = [i for _, i in cand[: max(1, args.max_per_image)]]
        # ensure at least two aligned examples when available
        aligned_added = sum(1 for i in selected if i < len(wheels) and wheels[i].get("resolved") == "aligned")
        if aligned_added < 2:
            for i in range(n):
                wr = wheels[i] if i < len(wheels) else {}
                if i not in selected and wr.get("resolved") == "aligned":
                    selected.append(i)
                    aligned_added += 1
                    if aligned_added >= 2:
                        break
        stem = Path(f).stem
        for i in selected:
            crop = crop_slot(i)
            if crop is None:
                continue
            crop_name = f"{stem}__s{i}.png"
            cv2.imwrite(str(OUT_CROPS / crop_name), crop)
            item_id = f"{f}#{i}"
            wr = wheels[i] if i < len(wheels) else {}
            prev = existing.get(item_id, {})
            eng = {
                "state": wr.get("state", ""),
                "digit": wr.get("digit", ""),
                "resolved": wr.get("resolved", ""),
                "conf": wr.get("conf", 0.0),
                "state_conf": wr.get("state_conf", 0.0),
                "digit_conf": wr.get("digit_conf", 0.0),
                "pair_conf": wr.get("pair_conf", 0.0),
                "reason": wr.get("reason", ""),
                "carry_ok": wr.get("carry_ok"),
                "last_wheel_estimated": bool(wr.get("last_wheel_estimated", False)),
            }
            items.append(
                {
                    "id": item_id,
                    "file": f,
                    "split": "test",
                    "slot_index": i,
                    "crop": crop_name,
                    "grid": [x_start, span],
                    "display_method": disp.get("method"),
                    "engine": eng,
                    "label": prev.get("label", ""),
                    "reviewed": bool(prev.get("reviewed", False)),
                    "reviewer": prev.get("reviewer", ""),
                }
            )
        if (idx + 1) % 20 == 0:
            print(f"processed {idx + 1}/{len(files)} images, items={len(items)}", flush=True)

    doc = {
        "schema": "slot_gt_v1",
        "slot_spec": {
            "labels": "0-9 aligned digit; T:d transition d -> (d+1)%10 (publish lower d); U unreadable/free-spinning",
            "geometry": {"slots": n, "y_start": y0f, "y_end": y1f, "slot_width_frac": width_frac},
        },
        "note": "Slot crops extracted from the v3 test split with the current engine grid; engine predictions are provisional hints, human labels via scripts/review_engine_gt.py (port 8767).",
        "items": items,
    }
    OUT_JSON.write_text(json.dumps(doc, ensure_ascii=False, indent=2))
    print(f"wrote {len(items)} slot items -> {OUT_JSON}, crops -> {OUT_CROPS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
