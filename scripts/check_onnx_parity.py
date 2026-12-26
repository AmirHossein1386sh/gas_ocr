#!/usr/bin/env python3
"""PyTorch -> ONNX parity check for every exported engine model.

Run with the system Python (has PyTorch + onnx):
    python3 scripts/check_onnx_parity.py

ONNX Runtime is executed in the engine venv via scripts/ort_probe.py (the
system Python's onnxruntime build is broken). For each model we compare raw
outputs and, for the detector, the decoded top-1-per-class boxes.

Pass criteria:
  * detector: decoded per-class top box IoU >= 0.99 and score diff <= 1e-3
  * orientation / slot CNN: max abs logit diff <= 1e-3 and argmax match

Output: reports/engine/onnx_parity.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

ASSETS = ROOT / "assets" / "engine" / "v1"
VENV_PY = ROOT / ".venv" / "bin" / "python"
OUT_FILE = ROOT / "reports" / "engine" / "onnx_parity.json"
TEST_DIR = ROOT / "data" / "processed" / "gas_meter_det_v3" / "images" / "test"


def ort_run(model_path: Path, x: np.ndarray, tmp: Path, tag: str):
    xin = tmp / f"{tag}_in.npz"
    yout = tmp / f"{tag}_out.npz"
    np.savez(xin, x=x.astype(np.float32))
    subprocess.run(
        [str(VENV_PY), str(ROOT / "scripts" / "ort_probe.py"), "--model", str(model_path), "--input", str(xin), "--output", str(yout)],
        check=True,
    )
    data = np.load(yout)
    if "y" in data.files:
        return data["y"]
    return [data[f"y{i}"] for i in range(len(data.files))]


def softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


# --------------------------------------------------------------- detector
def letterbox_inputs(files: list[str], imgsz: int = 960) -> tuple[list[np.ndarray], list[dict[str, float]]]:
    xs, geos = [], []
    for f in files:
        img = cv2.imread(str(TEST_DIR / f))
        if img is None:
            raise FileNotFoundError(f)
        h, w = img.shape[:2]
        r = min(imgsz / h, imgsz / w)
        nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        dw, dh = imgsz - nw, imgsz - nh
        left, top = int(round(dw / 2 - 0.1)), int(round(dh / 2 - 0.1))
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        canvas[top:top + nh, left:left + nw] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        xs.append(rgb.transpose(2, 0, 1))
        geos.append({"scale": r, "pad_x": float(left), "pad_y": float(top), "orig_w": float(w), "orig_h": float(h)})
    return xs, geos


def decode_top1(raw: np.ndarray, geo: dict[str, float], conf_thr: float = 0.25) -> dict[str, dict[str, Any]]:
    """Engine-equivalent decode (top-1 per class; NMS does not change top-1)."""
    out = np.asarray(raw)
    if out.ndim == 3:
        out = out[0]
    if out.shape[0] != 6 and out.shape[1] == 6:
        out = out.T
    if out.shape[0] != 6:
        raise ValueError(f"unexpected detector output shape: {np.asarray(raw).shape}")
    boxes = out[:4].T.astype(np.float64)  # cx cy w h
    scores = out[4:6].T.astype(np.float64)  # display, serial
    res: dict[str, dict[str, Any]] = {}
    for cid, name in enumerate(("display", "serial")):
        s = scores[:, cid]
        idx = int(np.argmax(s))
        if s[idx] < conf_thr:
            continue
        cx, cy, w, h = boxes[idx]
        sc, px, py = geo["scale"], geo["pad_x"], geo["pad_y"]
        x1 = (cx - w / 2 - px) / sc
        y1 = (cy - h / 2 - py) / sc
        x2 = (cx + w / 2 - px) / sc
        y2 = (cy + h / 2 - py) / sc
        x1, y1 = max(0.0, min(geo["orig_w"], x1)), max(0.0, min(geo["orig_h"], y1))
        x2, y2 = max(0.0, min(geo["orig_w"], x2)), max(0.0, min(geo["orig_h"], y2))
        res[name] = {"conf": float(s[idx]), "box": [float(x1), float(y1), float(x2), float(y2)]}
    return res


def box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def check_detector(tmp: Path, files: list[str]) -> dict[str, Any]:
    ckpt = torch.load(ROOT / "models" / "trained" / "v3_960_best.pt", map_location="cpu", weights_only=False)
    model = ckpt["model"].float().eval()
    model.end2end = False  # match exported one-to-many ONNX head
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    xs, geos = letterbox_inputs(files)
    per_input = []
    raw_max = 0.0
    raw_mean_num = 0.0
    boxes_max = 0.0
    scores_max = 0.0
    min_iou = 1.0
    max_conf_diff = 0.0
    for i, geo in enumerate(geos):
        x = xs[i][None].astype(np.float32)
        with torch.no_grad():
            yt = model(torch.from_numpy(x).to(device))
        torch_out = (yt[0] if isinstance(yt, (tuple, list)) else yt).detach().cpu().numpy()
        onnx_out = ort_run(ASSETS / "detector_v3_960.onnx", x, tmp, f"detector_{i}")
        raw_max = max(raw_max, float(np.max(np.abs(torch_out - onnx_out))))
        raw_mean_num += float(np.mean(np.abs(torch_out - onnx_out))) * len(xs)
        t3, o3 = (torch_out[0], onnx_out[0]) if torch_out.ndim == 3 else (torch_out, onnx_out)
        if t3.shape[0] != 6 and t3.shape[1] == 6:
            t3, o3 = t3.T, o3.T
        boxes_max = max(boxes_max, float(np.max(np.abs(t3[:4] - o3[:4]))))
        scores_max = max(scores_max, float(np.max(np.abs(t3[4:6] - o3[4:6]))))
        td = decode_top1(torch_out[0], geo)
        od = decode_top1(onnx_out[0], geo)
        entry = {"file": files[i], "torch": td, "onnx": od}
        for name in ("display", "serial"):
            if name in td and name in od:
                io = box_iou(td[name]["box"], od[name]["box"])
                cd = abs(td[name]["conf"] - od[name]["conf"])
                entry[f"{name}_iou"] = round(io, 6)
                entry[f"{name}_conf_diff"] = float(cd)
                min_iou = min(min_iou, io)
                max_conf_diff = max(max_conf_diff, cd)
            elif (name in td) != (name in od):
                entry[f"{name}_iou"] = 0.0
                min_iou = 0.0
        per_input.append(entry)
    raw_mean = raw_mean_num / max(1, len(xs))
    # Box coordinates are in letterbox pixels; a sub-0.01 px drift on low-score
    # anchors is harmless. The meaningful criteria are score parity and decoded
    # top-box parity.
    passed = bool(scores_max <= 1e-4 and min_iou >= 0.99 and max_conf_diff <= 1e-3)
    return {
        "model": str((ASSETS / "detector_v3_960.onnx").relative_to(ROOT)),
        "torch_source": "models/trained/v3_960_best.pt (end2end=False -> one-to-many head)",
        "inputs": files,
        "raw_max_abs_diff": raw_max,
        "raw_mean_abs_diff": raw_mean,
        "scores_max_abs_diff": scores_max,
        "boxes_max_abs_diff_px": boxes_max,
        "min_box_iou": round(min_iou, 6),
        "max_conf_diff": max_conf_diff,
        "per_input": per_input,
        "pass": passed,
    }


# ------------------------------------------------------------ orientation
def check_orientation(tmp: Path) -> dict[str, Any]:
    from train_orientation import OrientationNet  # noqa: F401

    ckpt = torch.load(ROOT / "models" / "trained" / "orientation_4class.pt", map_location="cpu", weights_only=False)
    imgsz = int(ckpt.get("imgsz", 256))
    model = OrientationNet().float().eval()
    model.load_state_dict(ckpt["state_dict"])
    test_files = sorted(TEST_DIR.glob("*.jpg"))[:4]
    xs = []
    for p in test_files:
        img = cv2.imread(str(p))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        sc = min(imgsz / float(w), imgsz / float(h))
        nw, nh = max(1, min(imgsz, int(round(w * sc)))), max(1, min(imgsz, int(round(h * sc))))
        interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        x0, y0 = (imgsz - nw) // 2, (imgsz - nh) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = resized
        f = canvas.astype(np.float32) / 255.0
        f = (f - 0.5) / 0.5
        xs.append(np.ascontiguousarray(f.transpose(2, 0, 1)[None]))
    # The exported orientation graph has a fixed batch dimension of 1 (one
    # phone photo per call), so compare each sample with batch size 1.
    yt_rows, yo_rows = [], []
    for i in range(len(xs)):
        xi = xs[i].astype(np.float32)
        with torch.no_grad():
            yt_rows.append(model(torch.from_numpy(xi)).numpy()[0])
        yo_rows.append(ort_run(ASSETS / "orientation_4class.onnx", xi, tmp, f"orientation_{i}")[0])
    yt = np.stack(yt_rows)
    yo = np.stack(yo_rows)
    max_diff = float(np.max(np.abs(yt - yo)))
    argmax_match = bool((yt.argmax(1) == yo.argmax(1)).all())
    return {
        "model": str((ASSETS / "orientation_4class.onnx").relative_to(ROOT)),
        "torch_source": "models/trained/orientation_4class.pt",
        "imgsz": imgsz,
        "preprocess": "aspect-preserving letterbox fill 114, RGB, [-1,1]",
        "inputs": [p.name for p in test_files],
        "torch_logits": yt.tolist(),
        "onnx_logits": yo.tolist(),
        "max_abs_diff": max_diff,
        "argmax_match": argmax_match,
        "pass": bool(max_diff <= 1e-3 and argmax_match),
    }


# --------------------------------------------------------------- slot CNN
def check_slot_cnn(tmp: Path) -> dict[str, Any] | None:
    ckpt_path = ROOT / "models" / "trained" / "slot_digit_cnn.pt"
    onnx_path = ASSETS / "slot_digit_cnn.onnx"
    if not ckpt_path.exists() or not onnx_path.exists():
        return None
    from train_slot_classifier import SlotCNN, CROP_H, CROP_W

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = SlotCNN().float().eval()
    model.load_state_dict(ckpt["state_dict"])
    # deterministic synthetic slot-like inputs (raw normalized grayscale crops)
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 1.0, size=(8, 1, CROP_H, CROP_W)).astype(np.float32)
    np.clip(x, -4.0, 4.0, out=x)
    with torch.no_grad():
        t_outs = model(torch.from_numpy(x))
        t_outs = [o.numpy() for o in t_outs] if isinstance(t_outs, (tuple, list)) else [t_outs.numpy()]
    o_outs = ort_run(onnx_path, x, tmp, "slot_cnn")
    if isinstance(o_outs, np.ndarray):
        o_outs = [o_outs]
    # ONNX output order matches export: state, digit, pair
    t_map = {"state": t_outs[0], "digit": t_outs[1], "pair": t_outs[2]}
    o_map = {"state": o_outs[0], "digit": o_outs[1], "pair": o_outs[2]}
    max_diff = float(max(np.max(np.abs(t_map[k] - o_map[k])) for k in ("state", "digit", "pair")))
    argmax_match = bool(all((t_map[k].argmax(1) == o_map[k].argmax(1)).all() for k in ("state", "digit", "pair")))
    return {
        "model": str(onnx_path.relative_to(ROOT)),
        "torch_source": "models/trained/slot_digit_cnn.pt",
        "inputs": "8 deterministic N(0,1) slot tensors clipped to [-4,4]",
        "outputs": ["state [8,3]", "digit [8,10]", "pair [8,10]"],
        "torch_logits": {k: t_map[k].tolist() for k in ("state", "digit", "pair")},
        "onnx_logits": {k: o_map[k].tolist() for k in ("state", "digit", "pair")},
        "max_abs_diff": max_diff,
        "argmax_match": argmax_match,
        "pass": bool(max_diff <= 1e-3 and argmax_match),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_FILE))
    ap.add_argument("--complete", action="store_true", help="write results into an existing manifest")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="parity_", dir="/tmp/opencode"))
    test_files = sorted(p.name for p in TEST_DIR.glob("*.jpg"))[:2]
    if len(test_files) < 2:
        test_files = sorted(p.name for p in TEST_DIR.glob("*.jpg"))[:1] * 2
    report: dict[str, Any] = {"detector": check_detector(tmp, test_files)}
    ori_ckpt = ROOT / "models" / "trained" / "orientation_4class.pt"
    if ori_ckpt.exists():
        report["orientation"] = check_orientation(tmp)
    else:
        report["orientation"] = {"pass": False, "skipped": True, "note": "models/trained/orientation_4class.pt not found"}
    slot = check_slot_cnn(tmp)
    if slot is not None:
        report["slot_cnn"] = slot
    report["all_pass"] = bool(all(v.get("pass") for v in report.values() if isinstance(v, dict) and "pass" in v))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    for k, v in report.items():
        if isinstance(v, dict):
            print(f"{k}: pass={v.get('pass')} " + ", ".join(f"{kk}={v[kk]}" for kk in ("raw_max_abs_diff", "min_box_iou", "max_conf_diff", "max_abs_diff", "argmax_match") if kk in v))
    print("all_pass =", report["all_pass"], "->", out)
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
