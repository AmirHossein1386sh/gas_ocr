"""YOLO26 ONNX detector (one-to-many head) with letterbox, decode and NMS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from .image_io import load_image

CLASS_NAMES = ("display", "serial")


@dataclass
class Detection:
    cls_id: int
    name: str
    conf: float
    xyxy: tuple[float, float, float, float]




def nms_indices(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    if boxes.size == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = inter / np.maximum(union, 1e-9)
        order = rest[iou <= iou_threshold]
    return keep


class OnnxDetector:
    """Runs ``v3_960_best.onnx`` (output ``[1, 6, 18900]``) on CPU ONNX Runtime.

    The exported model is one-to-many; boxes and class scores are post-processed
    here (letterbox -> decode -> per-class NMS -> top-1 per class). This mirrors
    the PyTorch model without requiring the heavier end-to-end export.
    """

    def __init__(
        self,
        model_path: str | Path,
        imgsz: int = 960,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.7,
        intra_threads: int = 0,
        inter_threads: int = 0,
    ) -> None:
        self.model_path = Path(model_path)
        self.imgsz = int(imgsz)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(intra_threads)
        so.inter_op_num_threads = int(inter_threads)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self._geo: dict[str, float] = {}

    def _letterbox(self, img: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        h, w = img.shape[:2]
        r = min(self.imgsz / float(h), self.imgsz / float(w))
        nw, nh = int(round(w * r)), int(round(h * r))
        nw, nh = max(1, nw), max(1, nh)
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        dw, dh = self.imgsz - nw, self.imgsz - nh
        left, right = int(round(dw / 2 - 0.1)), int(round(dw / 2 + 0.1))
        top, bottom = int(round(dh / 2 - 0.1)), int(round(dh / 2 + 0.1))
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        canvas[top:top + nh, left:left + nw] = resized
        self._geo = {"scale": r, "pad_x": float(left), "pad_y": float(top), "orig_w": float(w), "orig_h": float(h)}
        return canvas, self._geo

    def preprocess(self, img: np.ndarray) -> np.ndarray:
        canvas, _ = self._letterbox(img)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        x = rgb.astype(np.float32) / 255.0
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def decode(self, raw: np.ndarray, geo: dict[str, float], conf_threshold: float | None = None) -> list[Detection]:
        """Decode raw head output into original-image detections (top-1 per class)."""
        conf_threshold = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        out = np.asarray(raw)
        if out.ndim == 3:
            out = out[0]
        if out.ndim != 2:
            raise ValueError(f"unexpected detector output shape: {np.asarray(raw).shape}")
        if out.shape[0] in (6, 4 + len(CLASS_NAMES), 4 + 80) and out.shape[1] > out.shape[0]:
            out = out.T  # [N, 6] -> [6, N]
        if out.shape[1] < 4 + len(CLASS_NAMES):
            raise ValueError(f"unexpected detector output layout: {out.shape}")
        boxes_cxcywh = out[:, :4].astype(np.float32)
        cls_scores = out[:, 4:4 + len(CLASS_NAMES)].astype(np.float32)

        scale, pad_x, pad_y = geo["scale"], geo["pad_x"], geo["pad_y"]
        ow, oh = geo["orig_w"], geo["orig_h"]
        results: list[Detection] = []
        for cid in range(len(CLASS_NAMES)):
            scores = cls_scores[:, cid]
            mask = scores >= conf_threshold
            if not np.any(mask):
                continue
            b = boxes_cxcywh[mask]
            s = scores[mask]
            x1 = (b[:, 0] - b[:, 2] / 2.0 - pad_x) / scale
            y1 = (b[:, 1] - b[:, 3] / 2.0 - pad_y) / scale
            x2 = (b[:, 0] + b[:, 2] / 2.0 - pad_x) / scale
            y2 = (b[:, 1] + b[:, 3] / 2.0 - pad_y) / scale
            boxes = np.stack([np.clip(x1, 0, ow), np.clip(y1, 0, oh), np.clip(x2, 0, ow), np.clip(y2, 0, oh)], axis=1)
            keep = nms_indices(boxes, s, self.iou_threshold)
            # keep[0] is the highest-scoring box of this class.
            best = keep[0]
            bx = boxes[best]
            if bx[2] - bx[0] < 1.5 or bx[3] - bx[1] < 1.5:
                continue
            results.append(
                Detection(
                    cls_id=cid,
                    name=CLASS_NAMES[cid],
                    conf=float(s[best]),
                    xyxy=(float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])),
                )
            )
        results.sort(key=lambda d: -d.conf)
        return results

    def detect(self, img: np.ndarray, conf_threshold: float | None = None) -> list[Detection]:
        x = self.preprocess(img)
        raw = self.session.run(self.output_names, {self.input_name: x})[0]
        return self.decode(raw, dict(self._geo), conf_threshold=conf_threshold)

    def detect_numpy(self, img: np.ndarray, conf_threshold: float | None = None) -> dict[str, Any]:
        dets = self.detect(img, conf_threshold=conf_threshold)
        h, w = img.shape[:2]
        out: dict[str, Any] = {}
        for d in dets:
            x1, y1, x2, y2 = d.xyxy
            out[d.name] = {
                "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "norm": [round(x1 / w, 6), round(y1 / h, 6), round(x2 / w, 6), round(y2 / h, 6)],
                "conf": round(d.conf, 4),
            }
        return out


def detect_file(detector: OnnxDetector, path: str | Path) -> list[Detection]:
    """Convenience helper used by evaluation/parity scripts."""
    img = load_image(path)
    return detector.detect(img)
