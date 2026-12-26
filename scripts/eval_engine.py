#!/usr/bin/env python3
"""Evaluate the standalone engine on the v3 test calibration/holdout splits.

Run with the engine venv:
    .venv/bin/python scripts/eval_engine.py
    .venv/bin/python scripts/eval_engine.py --splits calibration,holdout --out reports/engine/eval_engine.json
    .venv/bin/python scripts/eval_engine.py --skip-ablation

Reports (clearly separated by evidence quality):
  * Detector: recall / IoU against human-annotated v3 test boxes.
  * Orientation: synthetic 90/180/270 rotation accuracy of the classifier
    (relative consistency), stored rotation distribution, and agreement with
    OCR-mined orientation pseudo-labels (pseudo-GT, not human truth).
  * OCR vs auto-GT (data/gt/ocr_gt.json, ``auto`` values): engine provisional
    labels, so before human review this mostly measures consistency/coverage.
  * OCR vs reviewed GT: when the OCR review UI has confirmed fields, these are
    real human-verified metrics. If none are confirmed, they are reported as
    pending rather than fabricated.
  * Filename numbers (A_<14 digits>, B_<4>_<11>): these are source/meter IDs,
    NOT printed serial numbers; they are not used as GT or hints.
  * Latency (warm, first image excluded per run) and quality/filter usage.
  * Ablation: raw vs fixed CLAHE vs adaptive filters on the calibration split
    (optional, controlled by --ablation-split / --ablation-limit).

No holdout tuning is performed; thresholds live in configs/engine.yaml and
were chosen from calibration observations only.
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gas_engine import MeterEngine  # noqa: E402
from gas_engine.image_io import load_image  # noqa: E402

V3 = ROOT / "data" / "processed" / "gas_meter_det_v3"
GT_DIR = ROOT / "data" / "gt"
BASE_CONFIG = ROOT / "configs" / "engine.yaml"
FIELDS = ("display", "serial")


def log(*a: Any) -> None:
    print(*a, flush=True)


# ----------------------------------------------------------------- GT boxes
def load_gt_boxes() -> dict[str, dict[str, list[list[float]]]]:
    out: dict[str, dict[str, list[list[float]]]] = {}
    for lp in sorted((V3 / "labels" / "test").glob("*.txt")):
        boxes: dict[str, list[list[float]]] = {"display": [], "serial": []}
        for line in lp.read_text().splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            cls = int(float(p[0]))
            name = {0: "display", 1: "serial"}.get(cls)
            if name is None:
                continue
            cx, cy, w, h = [float(x) for x in p[1:5]]
            boxes[name].append([max(0.0, cx - w / 2), max(0.0, cy - h / 2), min(1.0, cx + w / 2), min(1.0, cy + h / 2)])
        out[lp.stem] = boxes
    return out


def iou_xyxy(a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def best_iou(box: list[float], boxes: list[list[float]]) -> float:
    return max((iou_xyxy(box, b) for b in boxes), default=0.0)


# -------------------------------------------------------------- serial hints
def map_box_orientation(box: list[float], k: int) -> list[float]:
    """Map a normalized xyxy box from stored orientation to upright orientation.

    The engine corrects orientation with ``rotate_correct(img, k)`` (CCW by
    k*90). YOLO labels are in the stored image's coordinates, so detection
    boxes (computed after correction) must be compared against the box mapped
    through the same rotation.
    """
    x1, y1, x2, y2 = box
    k = int(k) % 4
    if k == 0:
        return [x1, y1, x2, y2]
    if k == 1:  # 90 deg CCW: (u, v) -> (v, 1 - u)
        return [y1, 1.0 - x2, y2, 1.0 - x1]
    if k == 2:  # 180 deg: (u, v) -> (1 - u, 1 - v)
        return [1.0 - x2, 1.0 - y2, 1.0 - x1, 1.0 - y1]
    # k == 3: 270 deg CCW / 90 deg CW: (u, v) -> (1 - v, u)
    return [1.0 - y2, x1, 1.0 - y1, x2]


# ------------------------------------------------------------- GT resolution
def gt_digits(value: Any) -> str:
    return "".join(ch for ch in str(value or "") if ch.isdigit())


def resolve_gt(item: dict[str, Any] | None, mode: str) -> dict[str, str | None]:
    """Return {'display': gt|None, 'serial': gt|None} for the requested mode.

    GT conventions: '?' = unreadable, '' = absent serial, digits otherwise.
    ``auto`` uses the provisional engine label stored by make_ocr_gt.py.
    ``reviewed`` uses only human-confirmed fields (None when unconfirmed).
    """
    out: dict[str, str | None] = {"display": None, "serial": None}
    if item is None:
        return out
    for field in FIELDS:
        sec = item.get(field, {}) or {}
        if mode == "auto":
            val = str(sec.get("auto", "") or "")
            out[field] = val
            continue
        if not sec.get("confirmed"):
            out[field] = None
            continue
        if sec.get("user_unreadable"):
            out[field] = "?"
        elif field == "serial" and sec.get("user_absent"):
            out[field] = ""
        elif sec.get("user") is not None:
            out[field] = str(sec.get("user"))
        else:
            out[field] = str(sec.get("auto", "") or "")
    return out


# ---------------------------------------------------------------- statistics
def mean(vals: list[float]) -> float:
    return float(sum(vals)) / len(vals) if vals else 0.0


def percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return float(s[idx])


def safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def field_metrics(records: list[dict[str, Any]], gts: dict[str, dict[str, str | None]], field: str) -> dict[str, Any]:
    """OCR metrics for one field against a GT map (file -> display/serial)."""
    n = len(records)
    det = 0
    accepted = 0
    gt_known = 0
    gt_eval = 0  # excludes '?' and (serial) absent
    accepted_with_gt = 0
    accepted_correct = 0
    accepted_wrong = 0
    lowconf = 0
    prov_correct = 0
    per_source: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.Counter())
    for r in records:
        f = r["file"]
        out = r[field]
        st = out.get("status")
        acc = bool(out.get("accepted"))
        is_det = st != "missing"
        if is_det:
            det += 1
        if acc:
            accepted += 1
        else:
            lowconf += 1 if is_det else 0
        gt = (gts.get(f) or {}).get(field)
        if gt is None:
            continue
        gt_known += 1
        src = r["source"]
        ps = per_source[src]
        if field == "serial" and gt == "":
            # Absent-serial GT: an accepted serial is a false positive; there
            # is no digit accuracy to evaluate for unaccepted/missing reads.
            if acc:
                accepted_with_gt += 1
                accepted_wrong += 1
                ps["accepted_gt"] += 1
                ps["accepted_wrong"] += 1
            continue
        if gt == "?":
            # GT unreadable: any accepted/published value is a false accept.
            if acc:
                accepted_with_gt += 1
                accepted_wrong += 1
                ps["accepted_gt"] += 1
                ps["accepted_wrong"] += 1
            continue
        gt_eval += 1
        out_digits = gt_digits(out.get("digits")) if field == "display" else gt_digits(out.get("text"))
        if out_digits == gt:
            prov_correct += 1
            ps["prov_correct"] += 1
        ps["gt_eval"] += 1
        if acc:
            accepted_with_gt += 1
            ps["accepted_gt"] += 1
            pred_digits = gt_digits(out.get("value_str")) if field == "display" else gt_digits(out.get("text"))
            if pred_digits == gt:
                accepted_correct += 1
                ps["accepted_correct"] += 1
            else:
                accepted_wrong += 1
                ps["accepted_wrong"] += 1
    return {
        "images": n,
        "detected": det,
        "coverage": round(safe_div(det, n), 4),
        "accepted": accepted,
        "accepted_rate": round(safe_div(accepted, n), 4),
        "low_confidence": lowconf,
        "gt_known": gt_known,
        "gt_evaluable": gt_eval,
        "provisional_correct": prov_correct,
        "provisional_accuracy": round(safe_div(prov_correct, gt_eval), 4),
        "accepted_with_gt": accepted_with_gt,
        "accepted_correct": accepted_correct,
        "accepted_wrong": accepted_wrong,
        "accepted_precision": round(safe_div(accepted_correct, accepted_with_gt), 4),
        "false_confident_rate": round(safe_div(accepted_wrong, n), 4),
        "false_confident_given_gt": round(safe_div(accepted_wrong, gt_eval), 4),
        "by_source": {
            k: {
                "gt_eval": v["gt_eval"],
                "prov_correct": v["prov_correct"],
                "accepted_gt": v["accepted_gt"],
                "accepted_correct": v["accepted_correct"],
                "accepted_wrong": v["accepted_wrong"],
            }
            for k, v in sorted(per_source.items())
        },
    }


def end2end_metrics(records: list[dict[str, Any]], gts: dict[str, dict[str, str | None]]) -> dict[str, Any]:
    n = len(records)
    status_counts = collections.Counter(r["status"] for r in records)
    ok = 0
    ok_correct = 0
    eval_ok = 0
    both_known = 0
    for r in records:
        f = r["file"]
        gt = gts.get(f) or {}
        dgt, sgt = gt.get("display"), gt.get("serial")
        is_ok = r["status"] == "ok"
        if is_ok:
            ok += 1
        if dgt is None or sgt is None:
            continue
        both_known += 1
        if dgt != "?" and sgt != "?":
            eval_ok += 1
        d = r["display"]
        s = r["serial"]
        d_pred = gt_digits(d.get("value_str"))
        s_pred = gt_digits(s.get("text"))
        d_ok = dgt != "?" and bool(d.get("accepted")) and d_pred == dgt
        if sgt == "":
            s_ok = not bool(s.get("accepted"))
        elif sgt == "?":
            s_ok = False
        else:
            s_ok = bool(s.get("accepted")) and s_pred == sgt
        if is_ok and d_ok and s_ok:
            ok_correct += 1
    return {
        "images": n,
        "status_counts": dict(status_counts),
        "ok_rate": round(safe_div(ok, n), 4),
        "evaluable_both_fields": eval_ok,
        "ok_correct_both": ok_correct,
        "ok_precision": round(safe_div(ok_correct, ok), 4),
        "false_confident_end2end": int(ok - ok_correct),
        "false_confident_end2end_rate": round(safe_div(ok - ok_correct, n), 4),
    }


def latency_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    # Exclude the first record (warm-up) when possible.
    warm = records[1:] if len(records) > 1 else records
    stages = ["orientation", "quality", "detect", "ocr_display", "ocr_serial", "total"]
    out: dict[str, Any] = {"samples": len(warm), "note": "first image excluded as warm-up"}
    for st in stages:
        vals = [float(r["timings_ms"].get(st, 0.0)) for r in warm]
        out[st] = {
            "mean": round(mean(vals), 1),
            "median": round(percentile(vals, 0.5), 1),
            "p95": round(percentile(vals, 0.95), 1),
        }
    return out


def filter_metrics(records: list[dict[str, Any]], gts_by_file: dict[str, Any]) -> dict[str, Any]:
    flags = collections.Counter()
    det_filters = collections.Counter()
    disp_methods = collections.Counter()
    ser_methods = collections.Counter()
    disp_filters = collections.Counter()
    ser_filters = collections.Counter()
    for r in records:
        for fl in r.get("warnings", []):
            flags[f"warning:{fl}"] += 1
        for fl in r.get("quality_flags", []):
            flags[f"quality:{fl}"] += 1
        df = r["filters_applied"]
        for op in df.get("detector", []):
            det_filters[op] += 1
        for op in df.get("display", []):
            disp_filters[op] += 1
        for op in df.get("serial", []):
            ser_filters[op] += 1
        disp_methods[str(r["display"].get("method"))] += 1
        ser_methods[str(r["serial"].get("method"))] += 1
    return {
        "warnings": dict(sorted(flags.items())),
        "detector_filters": dict(det_filters),
        "display_methods": dict(disp_methods),
        "serial_methods": dict(ser_methods),
        "display_filters": dict(disp_filters),
        "serial_filters": dict(ser_filters),
        "orientation_methods": dict(collections.Counter(r.get("orientation_method") for r in records)),
    }


# ------------------------------------------------------------- single image
def evaluate_one(engine: MeterEngine, file: str, split: str, source: str, gt_boxes: dict[str, Any]) -> dict[str, Any]:
    path = V3 / "images" / "test" / file
    t0 = time.perf_counter()
    res = engine.analyze_path(path)
    wall = (time.perf_counter() - t0) * 1000.0
    stem = Path(file).stem
    gtb_raw = gt_boxes.get(stem, {"display": [], "serial": []})
    k = int(res.get("image", {}).get("orientation_applied", 0)) // 90
    gtb = {field: [map_box_orientation(b, k) for b in gtb_raw.get(field, [])] for field in FIELDS}
    det_eval: dict[str, Any] = {}
    for field in FIELDS:
        det = res.get("detections", {}).get(field)
        boxes = gtb.get(field, [])
        if det is not None:
            io = best_iou(det["box_norm"], boxes) if boxes else 0.0
            det_eval[field] = {"present": True, "box_norm": det["box_norm"], "conf": det["conf"], "iou": round(io, 4), "gt_present": bool(boxes), "gt_boxes": len(boxes)}
        else:
            det_eval[field] = {"present": False, "box_norm": None, "conf": 0.0, "iou": 0.0, "gt_present": bool(boxes), "gt_boxes": len(boxes)}
    ori = res.get("image", {}).get("orientation", {})
    rec = {
        "file": file,
        "split": split,
        "source": source,
        "status": res.get("status"),
        "warnings": list(res.get("warnings", [])),
        "quality_flags": list(res.get("quality", {}).get("flags", [])),
        "quality_overall": res.get("quality", {}).get("overall"),
        "orientation_method": ori.get("method"),
        "orientation_k": int(ori.get("k", 0)),
        "orientation_applied": res.get("image", {}).get("orientation_applied"),
        "orientation_conf": ori.get("confidence"),
        "orientation_margin": ori.get("margin"),
        "orientation_ambiguous": bool(ori.get("ambiguous", False)),
        "orientation_probs": ori.get("probs"),
        "action": res.get("action"),
        "message_code": res.get("message_code"),
        "confidence": res.get("confidence"),
        "detections_eval": det_eval,
        "filters_applied": res.get("filters_applied", {}),
        "display": res.get("display", {}),
        "serial": res.get("serial", {}),
        "timings_ms": res.get("timings_ms", {}),
        "wall_ms": round(wall, 1),
    }
    return rec


# --------------------------------------------------------------- orientation
def eval_orientation(engine: MeterEngine, files: list[str], pseudo_test: dict[str, Any], recs: list[dict[str, Any]]) -> dict[str, Any]:
    # 0) visually reviewed orientation GT (agent-reviewed contact sheets;
    #    human confirmation pending) + full-resolver synthetic rotations.
    visual = None
    vgt_path = GT_DIR / "orientation_gt.json"
    if vgt_path.exists():
        vgt = json.loads(vgt_path.read_text()).get("images", {})
        cm = np.zeros((4, 4), dtype=np.int64)
        errors = []
        amb = 0
        accepted_wrong = []
        covered = 0
        for r in recs:
            g = vgt.get(r["file"])
            if not g:
                continue
            covered += 1
            truth = int(g["k"])
            pred = int(r.get("orientation_k", 0))
            cm[truth, pred] += 1
            if pred != truth:
                errors.append({"file": r["file"], "truth_k": truth, "pred_k": pred, "method": r.get("orientation_method"), "conf": r.get("orientation_conf"), "ambiguous": r.get("orientation_ambiguous")})
            if r.get("orientation_ambiguous"):
                amb += 1
            if r.get("status") == "ok" and pred != truth:
                accepted_wrong.append(r["file"])
        n = int(cm.sum())
        # Full resolver (fast + TTA + evidence + ambiguity) on 4-way rotations
        # of a fixed subset of test images.
        sub = files[:8]
        rtotal, rcorrect, ramb, rwrong_acc = 0, 0, 0, 0
        for f in sub:
            img = load_image(V3 / "images" / "test" / f)
            g = vgt.get(f)
            base_k = int(g["k"]) if g else int(engine._resolve_orientation(img)[1])
            for r in range(4):
                rot = img if r == 0 else np.ascontiguousarray(np.rot90(img, k=-r))
                info, kpred = engine._resolve_orientation(rot)
                expected = (base_k + r) % 4
                rtotal += 1
                if int(kpred) == expected:
                    rcorrect += 1
                else:
                    rwrong_acc += 1
                if info.get("ambiguous"):
                    ramb += 1
        visual = {
            "gt_file": str(vgt_path.relative_to(ROOT)),
            "gt_reviewer": "agent_visual_contact_sheet_pending_human_confirmation",
            "covered_images": covered,
            "accuracy": round(safe_div(int(np.trace(cm)), n), 4),
            "confusion_rows_truth_cols_pred": cm.tolist(),
            "errors": errors,
            "ambiguous": amb,
            "accepted_wrong_orientation": len(accepted_wrong),
            "stored_rotation_counts": {f"{k * 90}": int(v) for k, v in sorted(collections.Counter(int(r.get("orientation_k", 0)) for r in recs).items())},
            "resolver_synthetic_rotations": {
                "subset_images": len(sub),
                "trials": rtotal,
                "correct": rcorrect,
                "accuracy": round(safe_div(rcorrect, rtotal), 4),
                "wrong": rwrong_acc,
                "ambiguous": ramb,
                "note": "full _resolve_orientation (fast/TTA/evidence/ambiguity) on 0/90/180/270 rotations of a fixed 8-image subset; expected = (base_k + r) % 4",
            },
        }

    # 1) synthetic rotation consistency of the classifier alone
    cm = np.zeros((4, 4), dtype=np.int64)
    confs: list[float] = []
    total, correct = 0, 0
    per_file = []
    for f in files:
        img = load_image(V3 / "images" / "test" / f)
        base = engine.orientation.classify(img)
        k0 = int(base.get("k", 0))
        acc_file = 0
        for r in (1, 2, 3):
            rot = np.rot90(img, k=-r)  # clockwise by r*90
            rot = np.ascontiguousarray(rot)
            info = engine.orientation.classify(rot)
            pred = int(info.get("k", 0))
            expected = (k0 + r) % 4
            cm[expected, pred] += 1
            total += 1
            if pred == expected:
                correct += 1
                acc_file += 1
            confs.append(float(info.get("confidence", 0.0)))
        per_file.append({"file": f, "base_k": k0, "synthetic_correct": acc_file, "synthetic_total": 3})
    synth = {
        "images": len(files),
        "trials": total,
        "accuracy": round(safe_div(correct, total), 4),
        "mean_conf": round(mean(confs), 4),
        "confusion_rows_expected_cols_pred": cm.tolist(),
        "note": "Classifier predictions on each stored test image rotated clockwise by 90/180/270 relative to its own base prediction (measures 4-way rotation consistency, not absolute truth).",
    }

    # 2) agreement with OCR-mined orientation pseudo labels (not human GT)
    pseudo_total, pseudo_match, pseudo_hc_total, pseudo_hc_match = 0, 0, 0, 0
    for r in recs:
        f = r["file"]
        p = pseudo_test.get(f)
        if not p or p.get("c") is None:
            continue
        pseudo_total += 1
        ok = int(r.get("orientation_k", 0)) == int(p["c"])
        pseudo_match += int(ok)
        if float(p.get("conf", 0.0)) >= 0.75:
            pseudo_hc_total += 1
            pseudo_hc_match += int(ok)
    # 3) stored rotation distribution and confidence
    k_counts = collections.Counter(int(r.get("orientation_applied", 0)) // 90 for r in recs)
    methods = collections.Counter(r.get("orientation_method") for r in recs)
    conf_list = [float(r.get("orientation_conf") or 0.0) for r in recs]
    return {
        "visual_gt": visual,
        "synthetic_rotation": synth,
        "pseudo_agreement": {
            "labeled_test_images": pseudo_total,
            "overall_agreement": round(safe_div(pseudo_match, pseudo_total), 4),
            "high_conf_labeled": pseudo_hc_total,
            "high_conf_agreement": round(safe_div(pseudo_hc_match, pseudo_hc_total), 4),
            "note": "orientation_pseudo_eval.json labels were mined with OCR and used to train the classifier; agreement is a sanity check, not ground truth.",
        },
        "stored_rotation_counts_ccw_degrees": {f"{k * 90}": v for k, v in sorted(k_counts.items())},
        "methods": dict(methods),
        "mean_conf": round(mean(conf_list), 4),
        "low_conf_below_0.60": sum(1 for c in conf_list if c < 0.60),
    }


# ------------------------------------------------------------------ summary
def summarize(recs: list[dict[str, Any]], gt_items: dict[str, Any], pseudo_test: dict[str, Any] | None = None, engine: MeterEngine | None = None, files: list[str] | None = None) -> dict[str, Any]:
    # Detection metrics vs human boxes
    det: dict[str, Any] = {}
    for field in FIELDS:
        gt_present = [r for r in recs if r["detections_eval"][field]["gt_present"]]
        present = [r for r in recs if r["detections_eval"][field]["present"]]
        tp = [r for r in present if r["detections_eval"][field]["iou"] >= 0.5]
        tp75 = [r for r in present if r["detections_eval"][field]["iou"] >= 0.75]
        ious = [r["detections_eval"][field]["iou"] for r in gt_present if r["detections_eval"][field]["present"]]
        fp = [r for r in present if r["detections_eval"][field]["gt_present"] and r["detections_eval"][field]["iou"] < 0.5]
        fp_absent = [r for r in present if not r["detections_eval"][field]["gt_present"]]
        det[field] = {
            "gt_boxes": sum(int(r["detections_eval"][field].get("gt_boxes", 1 if r["detections_eval"][field]["gt_present"] else 0)) for r in recs),
            "gt_images": len(gt_present),
            "detected": len(present),
            "recall_at_0.5": round(safe_div(len(tp), len(gt_present)), 4),
            "recall_at_0.75": round(safe_div(len(tp75), len(gt_present)), 4),
            "mean_iou": round(mean(ious), 4) if ious else 0.0,
            "mean_conf": round(mean([r["detections_eval"][field]["conf"] for r in present]), 4) if present else 0.0,
            "false_positives_iou_lt_0.5": len(fp),
            "false_positives_gt_absent": len(fp_absent),
            "false_positives_total": len(fp) + len(fp_absent),
            "no_gt_box_detections": len(fp_absent),
        }

    # GT maps per mode
    modes = ("auto", "reviewed")
    gt_maps = {m: {r["file"]: resolve_gt(gt_items.get(r["file"]), m) for r in recs} for m in modes}
    reviewed_confirmed = {
        "display": sum(1 for r in recs if (gt_items.get(r["file"], {}).get("display", {}) or {}).get("confirmed")),
        "serial": sum(1 for r in recs if (gt_items.get(r["file"], {}).get("serial", {}) or {}).get("confirmed")),
    }
    ocr: dict[str, Any] = {}
    for m in modes:
        if m == "reviewed" and (reviewed_confirmed["display"] == 0 and reviewed_confirmed["serial"] == 0):
            ocr[m] = {
                "available": False,
                "confirmed": reviewed_confirmed,
                "note": "no human-confirmed OCR GT yet; run scripts/review_ocr_gt.py to verify/correct labels",
            }
            continue
        ocr[m] = {
            "available": True,
            "confirmed": reviewed_confirmed,
            "display": field_metrics(recs, gt_maps[m], "display"),
            "serial": field_metrics(recs, gt_maps[m], "serial"),
            "end2end": end2end_metrics(recs, gt_maps[m]),
        }

    # Slot-CNN v2 display diagnostics (transition / last-wheel / split).
    disp_accepted = [r for r in recs if r["display"].get("accepted")]
    slot_wheel_states = collections.Counter()
    slot_wheel_resolved = collections.Counter()
    for r in recs:
        for w in r["display"].get("wheels", []) or []:
            slot_wheel_states[str(w.get("state"))] += 1
            slot_wheel_resolved[str(w.get("resolved"))] += 1
    conf_vals = [float((r.get("confidence") or {}).get("inference", 0.0)) for r in recs]
    slot_metrics = {
        "display_accepted": len(disp_accepted),
        "accepted_with_transition_slot": sum(1 for r in disp_accepted if int(r["display"].get("transition_slots", 0)) > 0),
        "accepted_with_last_wheel_estimated_zero": sum(1 for r in disp_accepted if r["display"].get("last_wheel_estimated")),
        "accepted_with_split": sum(1 for r in disp_accepted if r["display"].get("split")),
        "accepted_with_carry_ok_false": sum(1 for r in disp_accepted if r["display"].get("carry_ok") is False),
        "accepted_using_slot_cnn": sum(1 for r in disp_accepted if r["display"].get("used_cnn")),
        "wheel_state_counts": dict(slot_wheel_states),
        "wheel_resolved_counts": dict(slot_wheel_resolved),
        "note": "Accepted transition accuracy can only be scored against human slot labels (data/gt/slot_gt.json via scripts/review_engine_gt.py); counts here are coverage diagnostics only.",
    }
    out: dict[str, Any] = {
        "images": len(recs),
        "splits": dict(collections.Counter(r["split"] for r in recs)),
        "sources": dict(collections.Counter(r["source"] for r in recs)),
        "detector": det,
        "ocr": ocr,
        "filename_number_note": "Numeric parts of A/B filenames are meter/source identifiers, NOT printed serial numbers (e.g. A_00882400012550 prints serial 55611978; B_0036_91977720001 prints 44745359). They are not used as GT or sanity hints.",
        "latency_ms": latency_metrics(recs),
        "filters": filter_metrics(recs, gt_items),
        "status_counts": dict(collections.Counter(r["status"] for r in recs)),
        "action_counts": dict(collections.Counter(str(r.get("action")) for r in recs)),
        "message_code_counts": dict(collections.Counter(str(r.get("message_code")) for r in recs)),
        "inference_confidence": {
            "mean": round(mean(conf_vals), 4),
            "below_0.40": sum(1 for c in conf_vals if c < 0.40),
            "ambiguous_orientation_outputs": sum(1 for r in recs if r.get("orientation_ambiguous")),
            "note": "inference_confidence = min(orientation_confidence, display_confidence); <0.40 => status=needs_retake/action=retry with no published values",
        },
        "slot_display": slot_metrics,
    }
    if pseudo_test is not None and engine is not None and files is not None:
        out["orientation"] = eval_orientation(engine, files, pseudo_test, recs)
    return out


# ----------------------------------------------------------------- ablation
def variant_config_dict(base: dict[str, Any], variant: str) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    det = cfg.setdefault("detector", {})
    disp = cfg.setdefault("ocr", {}).setdefault("display", {})
    mech = disp.setdefault("mechanical", {})
    ser = cfg.setdefault("ocr", {}).setdefault("serial", {})
    ori = cfg.setdefault("orientation", {})
    if variant == "raw":
        ori["ocr_fallback"] = False
        ori["tta"] = False
        ori["evidence_enabled"] = False
        det["adaptive_rescue"] = False
        det["fixed_ops"] = []
        disp["line_fallback"] = False
        mech["slot_variants"] = []
        mech["fixed_variants"] = []
        mech["use_slot_cnn"] = False
        ser["crop_variants"] = False
        ser["fixed_ops"] = []
    elif variant == "fixed":
        # Fixed unconditional CLAHE: every stage tries one fixed enhancement
        # instead of choosing filters from the quality flags.
        ori["ocr_fallback"] = False
        ori["tta"] = False
        ori["evidence_enabled"] = False
        det["adaptive_rescue"] = False
        det["fixed_ops"] = ["clahe:2.0"]
        disp["line_fallback"] = False
        ma = mech.setdefault("accept_mean_conf", 0.83)
        mi = mech.setdefault("accept_min_conf", 0.55)
        mech["slot_variants"] = []
        mech["fixed_variants"] = ["clahe:2.0"]
        mech["top_k"] = 1
        mech["accept_mean_conf"] = ma
        mech["accept_min_conf"] = mi
        mech["use_slot_cnn"] = False
        ser["crop_variants"] = False
        ser["fixed_ops"] = ["clahe:2.0"]
    elif variant == "adaptive":
        pass
    else:
        raise ValueError(f"unknown variant: {variant}")
    return cfg


def run_ablation(base_cfg: dict[str, Any], files: list[str], split: str, source_of: dict[str, str], gt_boxes: dict[str, Any], gt_items: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    adaptive_accepted: dict[str, str] = {}
    for variant in ("raw", "fixed", "adaptive"):
        cfg = variant_config_dict(base_cfg, variant)
        cfg_path = out_dir / f"variant_{variant}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        engine = MeterEngine(cfg_path)
        recs = []
        t0 = time.time()
        for f in files:
            recs.append(evaluate_one(engine, f, split, source_of[f], gt_boxes))
        gt_map = {r["file"]: resolve_gt(gt_items.get(r["file"]), "auto") for r in recs}
        lat = latency_metrics(recs)
        dm = field_metrics(recs, gt_map, "display")
        sm = field_metrics(recs, gt_map, "serial")
        e2e = end2end_metrics(recs, gt_map)
        res = {
            "images": len(recs),
            "elapsed_s": round(time.time() - t0, 1),
            "latency_ms": lat,
            "display": dm,
            "serial": sm,
            "end2end": e2e,
            "filters": filter_metrics(recs, gt_items),
            "_accepted_display": {r["file"]: gt_digits(r["display"].get("value_str")) for r in recs if r["display"].get("accepted")},
        }
        results[variant] = res
        log(
            f"  [{variant}] elapsed={res['elapsed_s']}s total={lat['total']['mean']}ms "
            f"det_disp={res['filters']['detector_filters']} disp_acc={dm['accepted']} ser_acc={sm['accepted']} "
            f"ok={res['end2end']['status_counts'].get('ok', 0)}"
        )

    # Agreement with adaptive accepted display readings (pseudo-reference only).
    adaptive_accepted = results["adaptive"]["_accepted_display"]
    for variant, res in results.items():
        acc_map = res.pop("_accepted_display")
        common = sorted(set(acc_map) & set(adaptive_accepted))
        agree = sum(1 for f in common if acc_map[f] == adaptive_accepted[f])
        res["display_agreement_with_adaptive_accepted"] = {
            "common_accepted": len(common),
            "agree": agree,
            "agreement_rate": round(safe_div(agree, len(common)), 4),
            "note": "pseudo-reference: compares accepted display strings to the adaptive config's accepted readings, not human truth",
        }
    return results


# --------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate standalone engine on v3 test splits")
    ap.add_argument("--config", default=str(BASE_CONFIG))
    ap.add_argument("--gt", default=str(GT_DIR / "ocr_gt.json"))
    ap.add_argument("--splits", default="calibration,holdout", help="comma list: calibration,holdout")
    ap.add_argument("--out", default=str(ROOT / "reports" / "engine" / "eval_engine.json"))
    ap.add_argument("--limit", type=int, default=0, help="limit images per split (debug)")
    ap.add_argument("--skip-orientation", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--only-ablation", action="store_true", help="skip main eval and run only the ablation")
    ap.add_argument("--ablation-split", default="calibration")
    ap.add_argument("--ablation-limit", type=int, default=0)
    ap.add_argument("--ablation-out", default=str(ROOT / "reports" / "engine" / "ablation.json"))
    args = ap.parse_args()

    split_doc = json.loads((GT_DIR / "test_split.json").read_text())
    all_files = sorted(split_doc.keys())
    gt_items: dict[str, Any] = {}
    if Path(args.gt).exists():
        gt_items = json.loads(Path(args.gt).read_text()).get("images", {})
    if not gt_items:
        log(f"WARNING: {args.gt} not found; OCR metrics will be reported with empty GT")
    gt_boxes = load_gt_boxes()
    pseudo_test = {f: v for f, v in json.loads((V3 / "orientation_pseudo_eval.json").read_text()).items() if v.get("split") == "test"}

    if args.only_ablation:
        return run_ablation_cli(args, all_files, split_doc, gt_boxes, gt_items)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    engine = MeterEngine(args.config)
    t0 = time.time()
    recs: list[dict[str, Any]] = []
    for split in splits:
        files = [f for f in all_files if split_doc[f]["split"] == split]
        if args.limit:
            files = files[: args.limit]
        log(f"[eval] split={split} images={len(files)}")
        for i, f in enumerate(files, 1):
            rec = evaluate_one(engine, f, split, split_doc[f]["source"], gt_boxes)
            recs.append(rec)
            if i % 10 == 0 or i == len(files):
                log(f"  [{i}/{len(files)}] elapsed={time.time() - t0:.0f}s")

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "config": str(Path(args.config).relative_to(ROOT)) if str(args.config).startswith(str(ROOT)) else str(args.config),
        "gt_file": str(Path(args.gt).relative_to(ROOT)) if str(args.gt).startswith(str(ROOT)) else str(args.gt),
        "gt_auto_note": "auto GT is provisional engine output; human-verified metrics appear under ocr.reviewed once labels are confirmed",
        "splits": {},
    }
    for split in splits:
        srecs = [r for r in recs if r["split"] == split]
        sfiles = [r["file"] for r in srecs]
        report["splits"][split] = summarize(srecs, gt_items, pseudo_test if not args.skip_orientation else None, engine if not args.skip_orientation else None, sfiles)
    # Combined view
    report["overall"] = summarize(recs, gt_items, pseudo_test if not args.skip_orientation else None, engine if not args.skip_orientation else None, [r["file"] for r in recs])
    report["records"] = recs

    # Print a readable summary
    for split in splits + ["overall"]:
        s = report["splits"][split] if split in report["splits"] else report["overall"]
        log(f"\n== {split} ({s['images']} images) ==")
        for field in FIELDS:
            d = s["detector"][field]
            log(f"  detector[{field}]: recall@.5={d['recall_at_0.5']} recall@.75={d['recall_at_0.75']} meanIoU={d['mean_iou']} meanConf={d['mean_conf']} fp={d['false_positives_iou_lt_0.5']}")
        if "orientation" in s:
            o = s["orientation"]
            vg = o.get("visual_gt") or {}
            log(f"  orientation: visual_gt_acc={vg.get('accuracy')} wrong={len(vg.get('errors', []))} ambiguous={vg.get('ambiguous')} accepted_wrong={vg.get('accepted_wrong_orientation')} resolver_synth={vg.get('resolver_synthetic_rotations', {}).get('accuracy')} | synthetic_acc={o['synthetic_rotation']['accuracy']} mean_conf={o['mean_conf']} pseudo_agree={o['pseudo_agreement']['overall_agreement']} rotations={o['stored_rotation_counts_ccw_degrees']} methods={o['methods']}")
        log(f"  statuses: {s['status_counts']} actions: {s.get('action_counts')} messages: {s.get('message_code_counts')}")
        sd = s.get("slot_display", {})
        log(f"  slot display: accepted={sd.get('display_accepted')} trans_acc={sd.get('accepted_with_transition_slot')} last_est={sd.get('accepted_with_last_wheel_estimated_zero')} split_acc={sd.get('accepted_with_split')} wheels={sd.get('wheel_state_counts')}")
        if s["ocr"].get("auto", {}).get("available"):
            a = s["ocr"]["auto"]
            log(f"  ocr.auto display: accepted={a['display']['accepted']} ({a['display']['accepted_rate']}) acc_prec={a['display']['accepted_precision']} acc_wrong={a['display']['accepted_wrong']} prov_acc={a['display']['provisional_accuracy']}")
            log(f"  ocr.auto serial : accepted={a['serial']['accepted']} ({a['serial']['accepted_rate']}) acc_prec={a['serial']['accepted_precision']} acc_wrong={a['serial']['accepted_wrong']} prov_acc={a['serial']['provisional_accuracy']}")
            log(f"  ocr.auto end2end: ok_rate={a['end2end']['ok_rate']} ok_precision={a['end2end']['ok_precision']} false_conf={a['end2end']['false_confident_end2end']}")
        else:
            log("  ocr.auto: not available (missing GT file)")
        rv = s["ocr"].get("reviewed", {})
        if rv.get("available"):
            log(f"  ocr.reviewed: display acc={rv['display']['accepted_precision']} serial acc={rv['serial']['accepted_precision']} end2end ok_precision={rv['end2end']['ok_precision']}")
        else:
            log(f"  ocr.reviewed: pending human review {rv.get('confirmed')}")
        lt = s["latency_ms"]
        log(f"  latency mean ms: total={lt['total']['mean']} detect={lt['detect']['mean']} disp={lt['ocr_display']['mean']} serial={lt['ocr_serial']['mean']} orient={lt['orientation']['mean']} median_total={lt['total']['median']} p95_total={lt['total']['p95']}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    log(f"\nwrote {out_path}")

    # ---- ablation on calibration split ----
    if not args.skip_ablation:
        rc = run_ablation_cli(args, all_files, split_doc, gt_boxes, gt_items)
        if rc:
            return rc
    return 0


def run_ablation_cli(args: argparse.Namespace, all_files: list[str], split_doc: dict[str, Any], gt_boxes: dict[str, Any], gt_items: dict[str, Any]) -> int:
    ab_files = [f for f in all_files if split_doc[f]["split"] == args.ablation_split]
    if args.ablation_limit:
        ab_files = ab_files[: args.ablation_limit]
    log(f"\n[ablation] split={args.ablation_split} images={len(ab_files)} variants=raw,fixed,adaptive")
    base_cfg = yaml.safe_load(Path(args.config).read_text())
    ab = run_ablation(base_cfg, ab_files, args.ablation_split, {f: split_doc[f]["source"] for f in all_files}, gt_boxes, gt_items, ROOT / "runs" / "engine_eval")
    ab_doc = {
        "split": args.ablation_split,
        "images": len(ab_files),
        "note": "raw = no adaptive/fixed filters and no slot variants/CNN/line fallback; fixed = unconditional CLAHE 2.0 at detector/serial/display slots (no CNN); adaptive = default config. Display/serial accuracy vs auto GT is self-referential (same engine produced auto GT); informative pre-review signals are detector box metrics, filter/quality traces, status counts, latency, and agreement with the adaptive config.",
        "variants": ab,
    }
    Path(args.ablation_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.ablation_out).write_text(json.dumps(ab_doc, ensure_ascii=False, indent=2))
    log(f"wrote {args.ablation_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
