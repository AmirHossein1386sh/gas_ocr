"""4-class image orientation classifier (ONNX, 0/90/180/270 clockwise rotations).

Preprocessing uses an aspect-preserving letterbox to a square input (pad fill
114, RGB, ``(x/255 - 0.5)/0.5``); the model is trained with limited geometric
augmentation (camera roll, perspective, crop) but no mirroring so that text
orientation stays meaningful.  Output logits are divided by the calibrated
temperature stored in the ONNX metadata before softmax.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from .image_io import rotate_correct

CLASS_NAMES = ("0", "90", "180", "270")
LETTERBOX_FILL = 114


def softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def letterbox_rgb(rgb: np.ndarray, imgsz: int, fill: int = LETTERBOX_FILL) -> np.ndarray:
    """Resize ``rgb`` keeping aspect ratio and centre-pad to ``imgsz`` square.

    Shared by the trainer and the runtime so preprocessing is identical.
    """
    h, w = rgb.shape[:2]
    imgsz = int(imgsz)
    if h <= 0 or w <= 0:
        return np.full((imgsz, imgsz, 3), fill, dtype=np.uint8)
    scale = min(imgsz / float(w), imgsz / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    nw = min(imgsz, nw)
    nh = min(imgsz, nh)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
    canvas = np.full((imgsz, imgsz, 3), int(fill), dtype=np.uint8)
    x0 = (imgsz - nw) // 2
    y0 = (imgsz - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return np.ascontiguousarray(canvas)


def tta_average(per_rotation_probs: np.ndarray) -> np.ndarray:
    """Exact 4-rotation TTA averaging in the original image frame.

    ``per_rotation_probs[j, c]`` is the probability of class ``c`` after
    rotating the stored image clockwise by ``j`` quarter-turns.  If the stored
    image is rotated clockwise by ``k`` relative to upright, the rotated copy
    is ``(k + j) % 4``, so ``q[k] = mean_j p_j[(k + j) % 4]``.  The mapping is
    a permutation per rotation, hence equivariant and bias-free.
    """
    pj = np.asarray(per_rotation_probs, dtype=np.float64)
    if pj.shape != (4, 4):
        raise ValueError(f"expected 4x4 per-rotation probabilities, got {pj.shape}")
    q = np.zeros(4, dtype=np.float64)
    for j in range(4):
        for k in range(4):
            q[k] += pj[j, (k + j) % 4]
    q /= 4.0
    total = float(q.sum())
    if total <= 0:
        return np.full(4, 0.25)
    return q / total


def normalize_letterbox(rgb_boxed: np.ndarray) -> np.ndarray:
    """uint8 HxWx3 RGB (already letterboxed) -> float32 [1,3,H,W] in [-1,1]."""
    x = rgb_boxed.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


class OrientationClassifier:
    """Predicts how many clockwise quarter-turns the image is rotated from upright.

    Training convention (see ``scripts/train_orientation.py``):
      class 0: upright; class 1: rotated 90 deg clockwise; class 2: 180; class 3: 270.
    Correction is done by ``rotate_correct(img, k)`` (counter-clockwise undo).
    Input: RGB aspect-preserving letterbox to ``imgsz`` square, [-1, 1].
    """

    def __init__(self, model_path: str | Path | None, imgsz: int = 256, input_name: str = "images", intra_threads: int = 0):
        self.model_path = Path(model_path) if model_path else None
        self.imgsz = int(imgsz)
        self.input_name = input_name
        self.temperature = 1.0
        self.session: ort.InferenceSession | None = None
        self.available = False
        if self.model_path is not None and self.model_path.exists():
            so = ort.SessionOptions()
            so.intra_op_num_threads = int(intra_threads)
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            shape = self.session.get_inputs()[0].shape
            if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int) and shape[2] > 32:
                self.imgsz = int(shape[2])
            try:
                meta = self.session.get_modelmeta().custom_metadata_map or {}
                if "temperature" in meta:
                    self.temperature = float(meta["temperature"])
                if "imgsz" in meta:
                    self.imgsz = int(meta["imgsz"])
                if "input_name" in meta:
                    self.input_name = meta["input_name"]
            except Exception:
                pass
            self.available = True

    def preprocess(self, img: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return normalize_letterbox(letterbox_rgb(rgb, self.imgsz))

    def probabilities(self, logits: np.ndarray) -> np.ndarray:
        z = np.asarray(logits, dtype=np.float64).reshape(-1)[:4] / max(1e-6, float(self.temperature))
        return softmax(z)

    def classify(self, img: np.ndarray) -> dict[str, Any]:
        if not self.available or self.session is None:
            return {
                "available": False,
                "k": 0,
                "degrees": 0,
                "confidence": 0.0,
                "margin": 0.0,
                "probs": [1.0, 0.0, 0.0, 0.0],
                "temperature": float(self.temperature),
            }
        out = self.session.run([self.output_name], {self.input_name: self.preprocess(img)})[0]
        probs = self.probabilities(out)
        k = int(np.argmax(probs))
        s = np.sort(probs)[::-1]
        return {
            "available": True,
            "k": k,
            "degrees": k * 90,
            "confidence": float(probs[k]),
            "margin": float(s[0] - s[1]) if len(s) > 1 else float(s[0]),
            "probs": [round(float(p), 5) for p in probs],
            "temperature": float(self.temperature),
        }

    def probabilities_batch(self, imgs: list[np.ndarray]) -> np.ndarray:
        """Calibrated probabilities for several BGR images in one session run."""
        if not imgs or not self.available or self.session is None:
            return np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(imgs), 1))
        x_all = np.concatenate([self.preprocess(im) for im in imgs], axis=0)
        rows = []
        try:
            out = self.session.run([self.output_name], {self.input_name: x_all})[0]
            rows = [np.asarray(out, dtype=np.float64).reshape(len(imgs), -1)[i, :4] for i in range(len(imgs))]
        except Exception:
            # Fixed batch-1 export: run each rotation separately.
            for i in range(len(imgs)):
                out = self.session.run([self.output_name], {self.input_name: x_all[i : i + 1]})[0]
                rows.append(np.asarray(out, dtype=np.float64).reshape(-1)[:4])
        z = np.stack(rows, axis=0) / max(1e-6, float(self.temperature))
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def correct(self, img: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        info = self.classify(img)
        return rotate_correct(img, info["k"]), info
