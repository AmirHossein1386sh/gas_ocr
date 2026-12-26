#!/usr/bin/env python3
"""Mine per-slot digit crops + conservative pseudo-labels from v3 train images.

Run with the engine venv:
    .venv/bin/python scripts/mine_slot_dataset.py --workers 6

Only ``data/processed/gas_meter_det_v3`` train images with trusted upright
orientation pseudo-labels are used (calibration/test images are never used for
training the display slot model). For each image we align the wheel grid using
the five black (integer) slots, then read all eight slots with PP-OCRv5 and a
few cheap enhancement variants. Raw crops and per-variant predictions are saved
so the training script can filter labels by confidence/agreement.

Outputs:
    data/processed/slot_dataset/shard_*.npz
    data/processed/slot_dataset/index.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gas_engine.image_io import rotate_correct  # noqa: E402
from gas_engine.ocr import _digit1  # noqa: E402
from gas_engine.preprocess import apply_ops  # noqa: E402

V3 = ROOT / "data" / "processed" / "gas_meter_det_v3"
OUT_DIR = ROOT / "data" / "processed" / "slot_dataset"
REC_MODEL = ROOT / "assets" / "engine" / "v1" / "ppocr_v5_en_rec_mobile.onnx"
CROP_H, CROP_W = 48, 40
X_STARTS = (0.05, 0.06, 0.07, 0.08, 0.09, 0.10)
SPANS = (0.82, 0.84, 0.86, 0.88, 0.90, 0.92)
VARIANTS = ("raw", "clahe:2.0", "gamma:0.55", "gamma:0.55|clahe:2.0")
Y0F, Y1F, SLOT_W_FRAC, PAD = 0.14, 0.86, 0.92, 8
GROUND_TRUTH_CLASSES = 0

_REC = None


def log(*a):
    print(*a, flush=True)


def valid_digits(text: str) -> bool:
    text = text or ""
    dg = re.sub(r"\D", "", text)
    return 8 <= len(dg) <= 16 and len(dg) >= 0.8 * max(1, len(text))


def load_trusted_orientation() -> dict[str, int]:
    pseudo = json.loads((V3 / "orientation_pseudo.json").read_text())
    out: dict[str, int] = {}
    for f, v in pseudo.items():
        if v.get("split") != "train":
            continue
        scores = v.get("scores", [])
        if not scores:
            continue
        eff = sorted([s + (0.2 if valid_digits(t) and s >= 0.5 else 0.0) for s, t in scores], reverse=True)
        if valid_digits(v.get("text", "")) and v.get("conf", 0) >= 0.75 and len(eff) > 1 and eff[0] - eff[1] >= 0.1:
            out[f] = int(v["c"])
    return out


def load_display_boxes() -> dict[str, list[tuple[float, float, float, float]]]:
    boxes: dict[str, list[tuple[float, float, float, float]]] = {}
    label_dir = V3 / "labels" / "train"
    for lp in label_dir.glob("*.txt"):
        arr = []
        for line in lp.read_text().splitlines():
            p = line.split()
            if len(p) >= 5 and int(float(p[0])) == GROUND_TRUTH_CLASSES:
                cx, cy, w, h = [float(x) for x in p[1:5]]
                arr.append((max(0.0, cx - w / 2), max(0.0, cy - h / 2), min(1.0, cx + w / 2), min(1.0, cy + h / 2)))
        if arr:
            boxes[lp.stem] = arr
    return boxes


def load_bgr(path: Path) -> np.ndarray:
    im = Image.open(path)
    im = ImageOps.exif_transpose(im).convert("RGB")
    rgb = np.asarray(im, dtype=np.uint8)
    return np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def rec_only(img: np.ndarray) -> tuple[str, float]:
    try:
        res = _REC(np.ascontiguousarray(img))
    except Exception:
        return "", 0.0
    txts = getattr(res, "txts", None) or ()
    scores = getattr(res, "scores", None) or ()
    if not txts:
        return "", 0.0
    return str(txts[0] or ""), float(scores[0]) if len(scores) else 0.0


def slot_crops(tight: np.ndarray, grid: tuple[float, float]) -> list[np.ndarray | None]:
    xs, span = grid
    h, w = tight.shape[:2]
    y0, y1 = int(round(Y0F * h)), int(round(Y1F * h))
    pitch = span / 8.0
    sw = pitch * SLOT_W_FRAC
    out: list[np.ndarray | None] = []
    for i in range(8):
        cx = xs + pitch * (i + 0.5)
        x1 = max(0, int(round((cx - sw / 2.0) * w)))
        x2 = min(w, int(round((cx + sw / 2.0) * w)))
        if x2 - x1 < 3:
            out.append(None)
            continue
        slot = np.ascontiguousarray(tight[y0:y1, x1:x2])
        padded = cv2.copyMakeBorder(slot, 0, 0, PAD, PAD, cv2.BORDER_REPLICATE)
        out.append((slot, np.ascontiguousarray(padded)))  # type: ignore[arg-type]
    return out


def read_slot_variants(padded: np.ndarray) -> list[dict]:
    preds: list[dict] = []
    for variant in VARIANTS:
        if variant == "raw":
            img = padded
        else:
            img = apply_ops(padded, variant.split("|"))
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        text, conf = rec_only(img)
        digit, exact = _digit1(text)
        preds.append({"variant": variant, "raw_text": text, "conf": round(float(conf), 4), "digit": digit if exact else "", "valid": bool(exact)})
    return preds


def best_pred(preds: list[dict]) -> dict:
    best = {"digit": "", "valid": False, "conf": 0.0, "ocr_conf": 0.0, "variant": "none", "raw_text": ""}
    for p in preds:
        eff = p["conf"] if p["valid"] else 0.0
        if eff > best["conf"]:
            best = {"digit": p["digit"], "valid": p["valid"], "conf": round(float(eff), 4), "ocr_conf": p["conf"], "variant": p["variant"], "raw_text": p["raw_text"]}
    return best


def score_grid(entries: list[dict], n_slots: int) -> tuple[float, float, float, int]:
    confs = np.array([e["conf"] for e in entries[:n_slots]], dtype=np.float64)
    valid = sum(1 for e in entries[:n_slots] if e["valid"])
    return float(confs.mean() + 0.5 * confs.min()), float(confs.mean()), float(confs.min()), int(valid)


def process_image(task: dict) -> dict | None:
    path = V3 / "images" / "train" / task["file"]
    try:
        img = load_bgr(path)
    except Exception:
        return None
    img = rotate_correct(img, int(task["c"]))
    h, w = img.shape[:2]
    x1, y1, x2, y2 = task["box"]
    X1, Y1, X2, Y2 = max(0, int(round(x1 * w))), max(0, int(round(y1 * h))), min(w, int(round(x2 * w))), min(h, int(round(y2 * h)))
    tight = np.ascontiguousarray(img[Y1:Y2, X1:X2])
    if tight.shape[0] < 16 or tight.shape[1] < 32:
        return None

    # --- stage 1: raw pass over all grids, first five (black) slots only ---
    coarse = []
    for span in SPANS:
        for xs in X_STARTS:
            sc = slot_crops(tight, (xs, span))
            entries = []
            for i in range(5):
                item = sc[i]
                if item is None:
                    entries.append({"digit": "", "valid": False, "conf": 0.0, "ocr_conf": 0.0, "variant": "none", "raw_text": ""})
                    continue
                text, conf = rec_only(item[1])  # type: ignore[index]
                digit, exact = _digit1(text)
                entries.append({"digit": digit if exact else "", "valid": bool(exact), "conf": round(float(conf), 4) if exact else 0.0, "ocr_conf": round(float(conf), 4), "variant": "raw", "raw_text": text})
            score, mean, mn, valid = score_grid(entries, 5)
            coarse.append({"grid": (xs, span), "score": score, "entries5": entries})
    coarse.sort(key=lambda c: c["score"], reverse=True)
    top = coarse[:2]

    # --- stage 2: refine first five slots of top grids ---
    refined = []
    for c in top:
        xs, span = c["grid"]
        sc = slot_crops(tight, (xs, span))
        entries = []
        for i in range(5):
            item = sc[i]
            if item is None:
                entries.append({"digit": "", "valid": False, "conf": 0.0, "ocr_conf": 0.0, "variant": "none", "raw_text": "", "preds": []})
                continue
            preds = read_slot_variants(item[1])  # type: ignore[index]
            best = best_pred(preds)
            best["preds"] = preds
            entries.append(best)
        score, mean, mn, valid = score_grid(entries, 5)
        refined.append({"grid": (xs, span), "score": score, "mean": mean, "min": mn, "valid": valid, "entries5": entries})
    refined.sort(key=lambda c: c["score"], reverse=True)
    best_grid = refined[0]
    xs, span = best_grid["grid"]

    # --- stage 3: all eight slots at chosen grid (variants + slot crops) ---
    sc = slot_crops(tight, (xs, span))
    images = []
    slots = []
    for i in range(8):
        item = sc[i]
        if item is None:
            slots.append({"slot": i, "label": "", "best": {}, "preds": [], "unanimous": False, "agreement": 0.0})
            continue
        raw_slot, padded = item  # type: ignore[misc]
        preds = read_slot_variants(padded)
        best = best_pred(preds)
        valid_digits = [p["digit"] for p in preds if p["valid"]]
        if valid_digits:
            top_digit = max(set(valid_digits), key=valid_digits.count)
            agreement = sum(1 for d in valid_digits if d == top_digit) / len(valid_digits)
            unanimous = bool(len(valid_digits) >= 2 and agreement == 1.0)
        else:
            top_digit, agreement, unanimous = "", 0.0, False
        resized = cv2.resize(raw_slot, (CROP_W, CROP_H), interpolation=cv2.INTER_AREA)
        images.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        slots.append(
            {
                "slot": i,
                "label": best["digit"],
                "label_conf": best["conf"],
                "label_ocr_conf": best["ocr_conf"],
                "label_variant": best["variant"],
                "raw_text": best["raw_text"],
                "agreement": round(float(agreement), 3),
                "unanimous": unanimous,
                "valid_votes": len(valid_digits),
                "top_digit": top_digit,
                "top_digit_share": round(float(agreement), 3),
                "preds": preds,
            }
        )
    return {
        "file": task["file"],
        "source": task["source"],
        "c": int(task["c"]),
        "grid": [xs, span],
        "grid_score": round(float(best_grid["score"]), 4),
        "grid_mean5": round(float(best_grid["mean"]), 4),
        "grid_min5": round(float(best_grid["min"]), 4),
        "grid_valid5": int(best_grid["valid"]),
        "tight_wh": [int(tight.shape[1]), int(tight.shape[0])],
        "images": np.stack(images).astype(np.uint8) if images else np.zeros((0, CROP_H, CROP_W, 3), dtype=np.uint8),
        "slots": slots,
    }


def worker(wid: int, tasks: list[dict], threads: int, q: mp.Queue) -> None:
    global _REC
    from rapidocr import RapidOCR
    from rapidocr.utils.typings import LangRec, OCRVersion, ModelType

    _REC = RapidOCR(
        params={
            "Rec.model_path": str(REC_MODEL),
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
            "Rec.lang_type": LangRec.EN,
            "Rec.rec_batch_num": 1,
            "Global.use_det": False,
            "Global.use_cls": False,
            "Global.use_rec": True,
            "Global.use_preprocess_img": False,
            "Global.log_level": "warning",
            "EngineConfig.onnxruntime.intra_op_num_threads": threads,
        }
    )
    img_arr, meta = [], []
    for n, task in enumerate(tasks):
        try:
            res = process_image(task)
        except Exception as e:  # keep the shard alive
            log(f"[w{wid}] error {task['file']}: {type(e).__name__}: {e}")
            res = None
        if res is not None:
            img_arr.append(res.pop("images"))
            meta.append(res)
        if (n + 1) % 10 == 0 or n + 1 == len(tasks):
            q.put((wid, n + 1, len(tasks), len(meta)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if img_arr:
        np.savez_compressed(OUT_DIR / f"shard_{wid:02d}.npz", images=np.concatenate(img_arr, axis=0))
    (OUT_DIR / f"shard_{wid:02d}.json").write_text(json.dumps(meta, ensure_ascii=False))
    q.put((wid, "done", len(tasks), len(meta)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    trusted = load_trusted_orientation()
    boxes = load_display_boxes()
    meta = {m["file"]: m for m in json.loads((V3 / "metadata.json").read_text()) if m["split"] == "train"}
    tasks = []
    for f, c in sorted(trusted.items()):
        stem = Path(f).stem
        if f not in meta or stem not in boxes:
            continue
        tasks.append({"file": f, "c": c, "source": meta[f]["source"], "box": boxes[stem][0]})
    if args.limit:
        tasks = tasks[: args.limit]
    log(f"trusted train upright bases with display box: {len(tasks)}; workers={args.workers} threads={args.threads}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in list(OUT_DIR.glob("shard_*")):
        old.unlink()

    # Interleave so each worker gets a mix of sources.
    tasks.sort(key=lambda t: (t["source"], t["file"]))
    shards: list[list[dict]] = [[] for _ in range(args.workers)]
    for i, t in enumerate(tasks):
        shards[i % args.workers].append(t)

    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(wid, shards[wid], args.threads, q)) for wid in range(args.workers) if shards[wid]]
    t0 = time.time()
    for p in procs:
        p.start()
    done = 0
    last_report = 0
    while done < len(procs):
        try:
            wid, n, total, kept = q.get(timeout=30)
        except Exception:
            if all(not p.is_alive() for p in procs):
                break
            continue
        if n == "done":
            done += 1
            log(f"[w{wid}] done kept={kept}/{total} elapsed={time.time() - t0:.0f}s")
        elif n - last_report >= 30:
            last_report = n
            log(f"[progress] w{wid} {n}/{total} kept={kept} elapsed={time.time() - t0:.0f}s")
    for p in procs:
        p.join(timeout=30)

    # Summary index.
    index = {"files": [], "n_slots_meta": 0, "images": 0}
    for jp in sorted(OUT_DIR.glob("shard_*.json")):
        arr = json.loads(jp.read_text())
        index["files"].append(jp.name)  # type: ignore[attr-defined]
        index["images"] += len(arr)  # type: ignore[operator]
        index["n_slots_meta"] += len(arr) * 8  # type: ignore[operator]
    index["grid_counts"] = {}
    (OUT_DIR / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2))
    log(f"finished images={index['images']} slots={index['n_slots_meta']} elapsed={time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
