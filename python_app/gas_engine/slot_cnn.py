"""Tiny per-wheel multi-head CNN for mechanical-display wheel slots.

Trained by ``scripts/train_slot_classifier.py`` on PP-OCR pseudo-labelled wheel
slots from the v3 train split plus synthetic mid-roll transitions and
unreadable slots.  Three outputs (logits):

* ``state``  : aligned / transition (mid-roll) / unreadable
* ``digit``  : digit 0-9 when the wheel is aligned
* ``pair``   : lower digit ``d`` of a transition ``d -> (d+1) % 10``

The engine aggregates these calibrated probabilities across image variants
and local geometry probes, applies the lower-digit rule, the carry constraint
and the last-wheel rule.  A single CNN probe never accepts a display by
itself; PP-OCR is kept as a verifier and for the raw/fixed ablations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

CROP_H, CROP_W = 48, 40
STATES = ("aligned", "transition", "unreadable")


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64) / max(1e-6, float(temperature))
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


class SlotDigitCnn:
    def __init__(self, model_path: str | Path | None, intra_threads: int = 0) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.available = False
        self.multi_head = False
        self.session = None
        self.input_name = "slot"
        self.output_names: list[str] = ["logits"]
        self.temperature = {"state": 1.0, "digit": 1.0, "pair": 1.0}
        if self.model_path is None or not self.model_path.exists():
            return
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(intra_threads)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.multi_head = all(n in self.output_names for n in ("state", "digit", "pair"))
        if not self.multi_head:
            self.output_names = self.output_names[:1]
        try:
            meta = self.session.get_modelmeta().custom_metadata_map or {}
            raw_t = meta.get("temperature", "")
            for part in str(raw_t).split(","):
                if "=" in part:
                    k, v = part.split("=", 1)
                    if k.strip() in self.temperature:
                        self.temperature[k.strip()] = float(v)
        except Exception:
            pass
        self.available = True

    @staticmethod
    def preprocess_slot(slot_bgr: np.ndarray) -> np.ndarray:
        """BGR slot crop -> float32 [1,48,40], grayscale per-image normalized."""
        img = slot_bgr
        if img.ndim == 2:
            gray = img
        else:
            if img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (CROP_W, CROP_H), interpolation=cv2.INTER_AREA)
        f = resized.astype(np.float32) / 255.0
        mean = float(f.mean())
        std = float(f.std())
        x = (f - mean) / (std + 0.06)
        return np.clip(x, -4.0, 4.0).astype(np.float32)

    def classify_batch(self, slots: list[np.ndarray]) -> list[dict[str, Any]]:
        """Return per-slot state/digit/pair distributions for BGR slot crops."""
        if not slots or not self.available or self.session is None:
            return []
        x = np.stack([self.preprocess_slot(s) for s in slots])[:, None, :, :]
        outputs = self.session.run(None, {self.input_name: np.ascontiguousarray(x)})
        by_name = dict(zip(self.output_names, outputs))
        out: list[dict[str, Any]] = []
        if self.multi_head:
            st_logits = np.asarray(by_name["state"], dtype=np.float64)
            dg_logits = np.asarray(by_name["digit"], dtype=np.float64)
            pr_logits = np.asarray(by_name["pair"], dtype=np.float64)
            st_probs = _softmax(st_logits, self.temperature["state"])
            dg_probs = _softmax(dg_logits, self.temperature["digit"])
            pr_probs = _softmax(pr_logits, self.temperature["pair"])
            for sp, dp, pp in zip(st_probs, dg_probs, pr_probs):
                s_k = int(np.argmax(sp))
                d_k = int(np.argmax(dp))
                p_k = int(np.argmax(pp))
                aligned_digit_conf = float(sp[0] * dp[d_k])
                transition_pair_conf = float(sp[1] * pp[p_k])
                out.append(
                    {
                        "state": STATES[s_k],
                        "state_idx": s_k,
                        "state_conf": float(sp[s_k]),
                        "state_probs": [float(v) for v in sp],
                        "digit": str(d_k),
                        "digit_conf": float(dp[d_k]),
                        "digit_probs": [float(v) for v in dp],
                        "pair": str(p_k),
                        "pair_conf": float(pp[p_k]),
                        "pair_probs": [float(v) for v in pp],
                        # Coarse-grid / legacy fields: confidence in an aligned digit.
                        "conf": aligned_digit_conf,
                        "aligned_digit_conf": aligned_digit_conf,
                        "transition_pair_conf": transition_pair_conf,
                        "probs": [float(v) for v in dp],
                    }
                )
        else:
            logits = np.asarray(outputs[0], dtype=np.float64)
            probs = _softmax(logits)
            for dp in probs:
                d_k = int(np.argmax(dp))
                out.append(
                    {
                        "state": "aligned",
                        "state_idx": 0,
                        "state_conf": 1.0,
                        "state_probs": [1.0, 0.0, 0.0],
                        "digit": str(d_k),
                        "digit_conf": float(dp[d_k]),
                        "digit_probs": [float(v) for v in dp],
                        "pair": "",
                        "pair_conf": 0.0,
                        "pair_probs": [0.0] * 10,
                        "conf": float(dp[d_k]),
                        "aligned_digit_conf": float(dp[d_k]),
                        "transition_pair_conf": 0.0,
                        "probs": [float(v) for v in dp],
                    }
                )
        return out
