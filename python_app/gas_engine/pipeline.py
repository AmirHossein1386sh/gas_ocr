"""End-to-end, stateless gas-meter OCR pipeline (reference implementation)."""

from __future__ import annotations

import hashlib
import math
import re
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import EngineConfig, load_config
from .crop import padded_crop
from .detector import Detection, OnnxDetector
from .image_io import load_image, rotate_clockwise, rotate_correct
from .ocr import PaddleOcrOnnx
from .orientation import OrientationClassifier, tta_average
from .postprocess import clean_display, clean_serial
from .preprocess import apply_ops, crop_variant_ops, rescue_ops, upscale_to_min_side
from .quality import analyze_quality

DISPLAY_NAME = "display"
SERIAL_NAME = "serial"
SCHEMA_VERSION = "1.0"


def _round(value: float, nd: int = 4) -> float:
    return round(float(value), nd)


def _bgr3(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(img, dtype=np.uint8)


class MeterEngine:
    """Standalone reference engine. Call ``analyze_*`` per image.

    Only immutable model sessions are kept between calls; all per-image state
    is local. ``_last_debug`` is a convenience for inspection/CLI debugging.
    """

    def __init__(self, config: str | Path | None = None, load_models: bool = True) -> None:
        self.cfg: EngineConfig = load_config(config)
        raw = self.cfg.raw
        self._last_debug: dict[str, Any] = {}
        self._config_hash = hashlib.sha256(self.cfg.config_path.read_bytes()).hexdigest()[:12]
        self.detector: OnnxDetector | None = None
        self.orientation: OrientationClassifier | None = None
        self.ocr: PaddleOcrOnnx | None = None
        if load_models:
            threads = int(raw.get("runtime", {}).get("onnx_intra_threads", 0))
            d = raw["detector"]
            self.detector = OnnxDetector(
                self.cfg.asset("detector"),
                imgsz=int(d.get("imgsz", 960)),
                conf_threshold=float(d.get("conf_threshold", 0.25)),
                iou_threshold=float(d.get("nms_iou", 0.70)),
                intra_threads=threads,
            )
            o = raw.get("orientation", {})
            o_model = self.cfg.asset("orientation") if o.get("enabled", True) else None
            self.orientation = OrientationClassifier(
                o_model,
                imgsz=int(o.get("imgsz", 256)),
                input_name=o.get("input_name", "images"),
                intra_threads=threads,
            )
            slot_cnn_path = self.cfg.asset("slot_cnn") if raw.get("paths", {}).get("slot_cnn") else None
            if slot_cnn_path is not None and not Path(slot_cnn_path).exists():
                slot_cnn_path = None
            self.ocr = PaddleOcrOnnx(
                self.cfg.asset("ocr_det"),
                self.cfg.asset("ocr_rec"),
                self.cfg.asset("ocr_cls"),
                slot_cnn_model=slot_cnn_path,
                intra_threads=threads,
                ocr_cfg=raw.get("ocr", {}),
            )

    # ================================================================== public
    def analyze_path(self, path: str | Path, debug_dir: str | Path | None = None, conf: float | None = None) -> dict[str, Any]:
        img = load_image(path)
        return self.analyze_array(img, debug_dir=debug_dir, source=str(path), conf=conf)

    def analyze_bytes(self, data: bytes, debug_dir: str | Path | None = None, conf: float | None = None) -> dict[str, Any]:
        img = load_image(data)
        return self.analyze_array(img, debug_dir=debug_dir, source="bytes", conf=conf)

    def analyze_array(
        self,
        img: np.ndarray,
        debug_dir: str | Path | None = None,
        source: str = "array",
        conf: float | None = None,
    ) -> dict[str, Any]:
        if self.detector is None or self.ocr is None:
            raise RuntimeError("engine was initialised with load_models=False")
        img = _bgr3(img)
        t_start = time.perf_counter()
        raw = self.cfg.raw
        timings: dict[str, float] = {}
        warnings: list[str] = []
        input_h, input_w = img.shape[:2]

        # 1) orientation (EXIF already applied by load_image) + rare OCR fallback
        t0 = time.perf_counter()
        ori_info, k = self._resolve_orientation(img)
        img_up = rotate_correct(img, k)
        timings["orientation"] = round((time.perf_counter() - t0) * 1000.0, 1)
        ori_min = float(raw.get("orientation", {}).get("min_conf", 0.60))
        if self.orientation is None or not self.orientation.available:
            warnings.append("orientation_model_unavailable")
        elif ori_info.get("method") == "ocr_fallback":
            warnings.append("orientation_ocr_fallback")
        elif float(ori_info.get("confidence", 0.0)) < ori_min:
            warnings.append("orientation_low_confidence")

        # 2) OpenCV quality analysis on the upright image
        t0 = time.perf_counter()
        quality = analyze_quality(img_up, raw.get("quality", {}))
        timings["quality"] = round((time.perf_counter() - t0) * 1000.0, 1)

        # 3) detection: raw first, adaptive rescue only when needed
        t0 = time.perf_counter()
        dets, detector_filters, det_trace = self._detect_with_rescue(img_up, quality, conf=conf)
        timings["detect"] = round((time.perf_counter() - t0) * 1000.0, 1)
        det_by_name = {d.name: d for d in dets}

        debug_crops: dict[str, np.ndarray] = {}

        # 4) display window
        t0 = time.perf_counter()
        disp_out = self._read_display(img_up, det_by_name.get(DISPLAY_NAME), debug_crops)
        timings["ocr_display"] = round((time.perf_counter() - t0) * 1000.0, 1)

        # 5) printed serial line
        t0 = time.perf_counter()
        ser_out = self._read_serial(img_up, det_by_name.get(SERIAL_NAME), debug_crops)
        timings["ocr_serial"] = round((time.perf_counter() - t0) * 1000.0, 1)

        timings["total"] = round((time.perf_counter() - t_start) * 1000.0, 1)

        # 6) status + confidence band + warnings
        # Conservative: never ok on an unconfirmed field or an ambiguous
        # orientation.  inference_confidence = min(orientation, display);
        # below confidence.retry_below no values are published and the app is
        # told to ask for a retake.
        disp_det = DISPLAY_NAME in det_by_name
        ser_det = SERIAL_NAME in det_by_name
        disp_ok = disp_out.get("status") == "ok"
        ser_ok = ser_out.get("status") == "ok"
        ori_ambiguous = bool(ori_info.get("ambiguous", False))
        ori_conf = float(ori_info.get("confidence", 0.0))
        if self.orientation is None or not self.orientation.available:
            ori_conf = 0.0
        if not disp_det:
            display_conf = 0.0
        elif disp_ok:
            display_conf = float(disp_out.get("effective_conf", 0.0))
        else:
            display_conf = float(disp_out.get("ocr_conf", 0.0))
        inference_conf = max(0.0, min(ori_conf, display_conf))
        retry_below = float(raw.get("confidence", {}).get("retry_below", 0.40))

        if disp_out.get("last_wheel_estimated"):
            warnings.append("last_wheel_estimated")
        if ori_ambiguous:
            warnings.append("orientation_ambiguous")
        if inference_conf < retry_below:
            warnings.append("inference_low_confidence")

        message_code = ""
        if not disp_det or disp_out.get("status") == "missing":
            status = "needs_retake"
            message_code = "retry_display_not_detected" if not disp_det else "retry_display_not_recognized"
            warnings.append("display_not_detected" if not disp_det else "display_not_recognized")
        elif inference_conf < retry_below:
            status = "needs_retake"
            message_code = "retry_low_confidence"
            warnings.append("display_low_confidence" if not disp_ok else "inference_retry")
        elif not disp_ok:
            status = "low_confidence"
            message_code = "review_display"
            warnings.append("display_low_confidence")
        elif not ser_det:
            status = "low_confidence"
            message_code = "review_serial_not_detected"
            warnings.append("serial_not_detected")
        elif not ser_ok:
            status = "low_confidence"
            message_code = "review_serial"
            warnings.append("serial_low_confidence")
        elif ori_ambiguous:
            status = "low_confidence"
            message_code = "review_orientation_ambiguous"
        else:
            status = "ok"

        if status == "ok":
            action = "accept"
            message_code = "accept"
        elif status == "needs_retake":
            action = "retry"
        else:
            action = "review"

        # Retry: suppress every published value, keeping provisional digits and
        # candidates for debugging only.
        if action == "retry":
            for field_out in (disp_out, ser_out):
                if field_out.get("status") in ("ok", "low_confidence"):
                    field_out["accepted"] = False
                    field_out["status"] = "low_confidence"
                    field_out["value_str"] = ""
                    field_out["value"] = None
                    field_out["text"] = field_out.get("digits", "")
                else:
                    field_out["value_str"] = ""
                    field_out["value"] = None
            disp_ok = False
            ser_ok = False

        confidence_public = {
            "inference": round(inference_conf, 5),
            "orientation": round(ori_conf, 5),
            "display": round(display_conf, 5),
            "retry_below": round(retry_below, 4),
        }

        detections_public: dict[str, Any] = {}
        for name, det in det_by_name.items():
            x1, y1, x2, y2 = det.xyxy
            detections_public[name] = {
                "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "box_norm": [round(x1 / img_up.shape[1], 6), round(y1 / img_up.shape[0], 6), round(x2 / img_up.shape[1], 6), round(y2 / img_up.shape[0], 6)],
                "conf": round(float(det.conf), 4),
            }

        result: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "action": action,
            "message_code": message_code,
            "confidence": confidence_public,
            "source": source,
            "image": {
                "input_width": int(input_w),
                "input_height": int(input_h),
                "width": int(img_up.shape[1]),
                "height": int(img_up.shape[0]),
                "orientation_applied": int(k * 90),  # CCW correction in degrees
                "orientation": ori_info,
            },
            "quality": quality,
            "filters_applied": {
                "detector": list(detector_filters),
                "display": list(disp_out.get("filters", [])),
                "serial": list(ser_out.get("filters", [])),
            },
            "detector_filters": list(detector_filters),
            "detections": detections_public,
            "display": disp_out,
            "serial": ser_out,
            "warnings": warnings,
            "versions": self._versions(),
            "timings_ms": timings,
        }
        if debug_dir is not None:
            result["debug"] = self._dump_debug(debug_dir, img_up, det_by_name, debug_crops, result)
        self._last_debug = {
            "crops": debug_crops,
            "image_upright": img_up,
            "detections": det_by_name,
            "detector_trace": det_trace,
        }
        return result

    # ============================================================= orientation
    @staticmethod
    def _softmax4(z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64).reshape(-1)[:4]
        z = z - np.max(z)
        e = np.exp(z)
        return e / np.sum(e)

    @staticmethod
    def _red_fractions(crop: np.ndarray) -> tuple[float, float]:
        hsv = cv2.cvtColor(_bgr3(crop), cv2.COLOR_BGR2HSV)
        m = cv2.bitwise_or(
            cv2.inRange(hsv, (0, 70, 50), (12, 255, 255)),
            cv2.inRange(hsv, (168, 70, 50), (180, 255, 255)),
        ) > 0
        w = m.shape[1]
        if w < 2:
            return 0.0, 0.0
        mid = w // 2
        return float(m[:, :mid].mean()), float(m[:, mid:].mean())

    def _slot_legibility_score(self, tight: np.ndarray) -> float:
        raw = self.cfg.raw
        mech = raw.get("ocr", {}).get("display", {}).get("mechanical", {})
        if self.ocr is None or getattr(self.ocr, "slot_cnn", None) is None or not self.ocr.slot_cnn.available:
            return 0.0
        n = int(mech.get("slots", 8))
        y0f, y1f = float(mech.get("y_start", 0.14)), float(mech.get("y_end", 0.86))
        width_frac = float(mech.get("slot_width_frac", 0.92))
        x_start, span = 0.08, 0.88
        img = _bgr3(tight)
        h, w = img.shape[:2]
        y0, y1 = max(0, int(round(y0f * h))), min(h, int(round(y1f * h)))
        if y1 - y0 < 4 or w < 16:
            return 0.0
        pitch = span / float(n)
        sw = pitch * width_frac
        crops = []
        for i in range(n):
            cx = x_start + pitch * (i + 0.5)
            sx1 = max(0, int(round((cx - sw / 2.0) * w)))
            sx2 = min(w, int(round((cx + sw / 2.0) * w)))
            if sx2 - sx1 < 3:
                return 0.0
            crops.append(np.ascontiguousarray(img[y0:y1, sx1:sx2]))
        preds = self.ocr.slot_cnn.classify_batch(crops)
        if not preds:
            return 0.0
        scores = []
        for p in preds:
            sp = np.asarray(p["state_probs"], dtype=np.float64)
            dp = np.asarray(p["digit_probs"], dtype=np.float64)
            pp = np.asarray(p["pair_probs"], dtype=np.float64)
            scores.append(max(float(sp[0] * dp.max()), 0.85 * float(sp[1] * pp.max())))
        return float(np.mean(scores))

    def _orientation_cues(
        self,
        img: np.ndarray,
        cand: int,
        ocfg: dict[str, Any],
        prior: np.ndarray,
    ) -> tuple[dict[str, Any], dict[int, float]]:
        """Independent orientation cues evaluated on one candidate rotation.

        Returns (debug info, extra log-odds votes per rotation index).  A cue
        only ever votes for the rotation in which it was *observed* upright, so
        conflicting cues cancel instead of being silently overridden.
        """
        assert self.detector is not None and self.ocr is not None
        raw = self.cfg.raw
        wcfg = ocfg.get("evidence_weights", {}) or {}
        img_c = rotate_correct(img, cand)
        dets = self.detector.detect(img_c)
        by = {d.name: d for d in dets}
        disp, ser = by.get(DISPLAY_NAME), by.get(SERIAL_NAME)
        info: dict[str, Any] = {"candidate": cand}
        extra = np.zeros(4, dtype=np.float64)

        # detector display/serial presence
        if disp is not None:
            w = float(wcfg.get("det_display", 1.5)) * float(disp.conf)
            extra[cand] += w
            info["det_display"] = {"vote": cand, "conf": round(float(disp.conf), 4), "log_odds": round(w, 3)}
        if ser is not None:
            w = float(wcfg.get("det_serial", 2.0)) * float(ser.conf)
            extra[cand] += w
            info["det_serial"] = {"vote": cand, "conf": round(float(ser.conf), 4), "log_odds": round(w, 3)}

        cpad = raw.get("crop", {})
        if disp is not None:
            tight = padded_crop(img_c, disp.xyxy, 0.0, 0.0, kind="display_tight").image
            padded = padded_crop(
                img_c, disp.xyxy, float(cpad.get("display_pad_x", 0.10)), float(cpad.get("display_pad_y", 0.10)), kind="display_padded"
            ).image
            # red odometer wheel on the right when upright
            left_f, right_f = self._red_fractions(tight)
            min_area = float(ocfg.get("red_cue_min_area", 0.015))
            if right_f >= min_area and right_f > 1.6 * left_f + 0.01:
                w = float(wcfg.get("red_cue", 1.5)) * min(1.0, right_f / max(1e-6, 2.0 * min_area))
                extra[cand] += w
                info["red_cue"] = {"vote": cand, "left": round(left_f, 4), "right": round(right_f, 4), "log_odds": round(w, 3)}

            # PaddleOCR 0/180 text-line classifier on an upscaled display line
            min_h = int(ocfg.get("evidence_min_crop_height", 50))
            cls_min = float(ocfg.get("evidence_line_cls_min_conf", 0.75))
            if padded.size and min_h > 0:
                proc, factor = upscale_to_min_side(_bgr3(padded), min_h, 3.0)
                cls = self.ocr.recognize_textline_cls(proc)
                if cls.get("available") and float(cls.get("conf", 0.0)) >= cls_min:
                    w = float(wcfg.get("line_cls", 2.2)) * float(cls["conf"])
                    if cls["label"] == "180":
                        target = (cand + 2) % 4
                    else:
                        target = cand
                    extra[target] += w
                    info["line_cls"] = {
                        "vote": target,
                        "label": cls["label"],
                        "conf": round(float(cls["conf"]), 4),
                        "upscale": round(float(factor), 2),
                        "log_odds": round(w, 3),
                    }

            # slot-CNN legibility (high only when wheels are upright/readable)
            leg = self._slot_legibility_score(tight)
            if leg >= 0.50:
                w = float(wcfg.get("slot_legibility", 2.0)) * leg
                extra[cand] += w
                info["slot_legibility"] = {"vote": cand, "score": round(leg, 4), "log_odds": round(w, 3)}

        if ser is not None:
            s_cfg = raw.get("ocr", {}).get("serial", {})
            min_d, max_d = int(s_cfg.get("min_digits", 8)), int(s_cfg.get("max_digits", 16))
            ser_min = float(ocfg.get("evidence_serial_min_conf", 0.75))
            crop = padded_crop(
                img_c, ser.xyxy, float(cpad.get("serial_pad_x", 0.12)), float(cpad.get("serial_pad_y", 0.30)), kind="serial"
            ).image
            best: tuple[float, str] | None = None
            for ops in ([], ["grayscale", "clahe:2.0"]):
                try:
                    proc = _bgr3(apply_ops(crop, ops)) if ops else _bgr3(crop)
                except Exception:
                    continue
                proc, _ = upscale_to_min_side(proc, int(s_cfg.get("upscale_min_height", 72)), float(s_cfg.get("max_upscale", 3.0)))
                text, c = self.ocr.recognize_rec(proc)
                cs = clean_serial(text, min_d, max_d)
                if cs["valid"] and float(c) >= ser_min and (best is None or float(c) > best[0]):
                    best = (float(c), cs["text"])
                    if c >= 0.93:
                        break
            if best is not None:
                w = float(wcfg.get("serial_ocr", 2.0)) * best[0]
                extra[cand] += w
                info["serial_ocr"] = {"vote": cand, "digits": best[1], "conf": round(best[0], 4), "log_odds": round(w, 3)}
        return info, {int(i): float(extra[i]) for i in range(4) if abs(extra[i]) > 1e-12}

    def _orientation_ocr_fallback(self, img: np.ndarray, info: dict[str, Any], k: int, ocfg: dict[str, Any]) -> tuple[dict[str, Any], int]:
        """Legacy serial-OCR search used only by the raw ablation path."""
        raw = self.cfg.raw
        if not ocfg.get("ocr_fallback", True) or self.detector is None or self.ocr is None:
            return info, k
        fb_min = float(ocfg.get("ocr_fallback_min_conf", 0.88))
        s_cfg = raw.get("ocr", {}).get("serial", {})
        min_d, max_d = int(s_cfg.get("min_digits", 8)), int(s_cfg.get("max_digits", 16))
        cpad = raw.get("crop", {})
        best: tuple[float, int, str, float] | None = None
        for cand in [k] + [j for j in range(4) if j != k]:
            img_c = rotate_correct(img, cand)
            dets = self.detector.detect(img_c)
            ser = next((d for d in dets if d.name == SERIAL_NAME), None)
            if ser is None:
                continue
            crop = padded_crop(img_c, ser.xyxy, float(cpad.get("serial_pad_x", 0.12)), float(cpad.get("serial_pad_y", 0.30)), kind="serial").image
            for ops in ([], ["grayscale", "clahe:2.0"]):
                proc = _bgr3(apply_ops(crop, ops)) if ops else crop
                text, c = self.ocr.recognize_rec(proc)
                cs = clean_serial(text, min_d, max_d)
                if cs["valid"] and c >= fb_min:
                    score = float(c) + (0.02 if cand == k else 0.0)
                    if best is None or score > best[0]:
                        best = (score, cand, cs["text"], float(c))
                    if c >= 0.93:
                        break
        if best is not None and best[1] != k:
            _, new_k, digits, fb_conf = best
            info = dict(info)
            info["classifier_k"] = k
            info["classifier_confidence"] = float(info.get("confidence", 0.0))
            info["classifier_probs"] = list(info.get("probs", []))
            info["k"] = int(new_k)
            info["degrees"] = int(new_k) * 90
            info["method"] = "ocr_fallback"
            info["fallback_serial"] = digits
            info["fallback_conf"] = round(fb_conf, 4)
            probs = [0.0, 0.0, 0.0, 0.0]
            probs[new_k] = round(fb_conf, 5)
            info["probs"] = probs
            info["confidence"] = round(fb_conf, 5)
            info["margin"] = round(fb_conf, 5)
            return info, new_k
        return info, k

    def _resolve_orientation(self, img: np.ndarray) -> tuple[dict[str, Any], int]:
        """Resolve 0/90/180/270 clockwise rotation with calibrated TTA + evidence.

        Decision ladder (thresholds in configs/engine.yaml ``orientation``):
          1. fast path: calibrated classifier prob >= fast_prob and margin >= fast_margin;
          2. 4-rotation TTA: exact class-equivariant averaging q[k]=mean_j p_j[(k+j)%4],
             accepted when prob >= accept_prob and margin >= accept_margin;
          3. independent evidence on the top-2 candidates fused as log-odds with
             the TTA prior (detector boxes, 0/180 text-line cls, serial OCR,
             red-right odometer wheel, slot legibility);
          4. otherwise ambiguous=True (never status=ok; app asks rotate/retry).
        """
        raw = self.cfg.raw
        ocfg = raw.get("orientation", {})
        if self.orientation is None or not self.orientation.available:
            return {
                "available": False,
                "k": 0,
                "degrees": 0,
                "confidence": 0.0,
                "margin": 0.0,
                "ambiguous": False,
                "probs": [1.0, 0.0, 0.0, 0.0],
                "evidence": {},
                "method": "unavailable",
            }, 0
        info = self.orientation.classify(img)
        info["method"] = "classifier"
        info["ambiguous"] = False
        info["evidence"] = {}
        raw_probs = np.asarray(info.get("probs", [1, 0, 0, 0]), dtype=np.float64)
        k = int(np.argmax(raw_probs))
        top = float(np.sort(raw_probs)[::-1][0])
        margin = float(np.sort(raw_probs)[::-1][0] - np.sort(raw_probs)[::-1][1])
        fast_prob = float(ocfg.get("fast_prob", 0.95))
        fast_margin = float(ocfg.get("fast_margin", 0.55))
        tta_on = bool(ocfg.get("tta", True))
        evidence_on = bool(ocfg.get("evidence_enabled", True))
        min_conf = float(ocfg.get("min_conf", 0.60))

        if (not tta_on and not evidence_on):
            # Raw ablation path: single classifier pass + optional legacy OCR fallback.
            info["k"], info["degrees"] = k, k * 90
            info["confidence"], info["margin"] = round(top, 5), round(margin, 5)
            info["classifier_k"] = k
            info["classifier_probs"] = [round(float(p), 5) for p in raw_probs]
            if top < min_conf:
                return self._orientation_ocr_fallback(img, info, k, ocfg)
            return info, k

        override_margin = float(ocfg.get("evidence_override_margin", 1.0))
        conflict_min = float(ocfg.get("evidence_flip_min", 0.60))

        # 1) fast path (with a cheap contradiction guard when k != 0)
        if top >= fast_prob and margin >= fast_margin:
            fast_k = k
            conflict = False
            if fast_k != 0 and evidence_on and self.detector is not None and self.ocr is not None:
                # Overconfident wrong 180/90/270 on atypical upright photos is
                # caught when independent cues clearly support rotation 0.
                _, extra0 = self._orientation_cues(img, 0, ocfg, raw_probs)
                _, extrak = self._orientation_cues(img, fast_k, ocfg, raw_probs)
                v0 = float(extra0.get(0, 0.0))
                vk = float(extrak.get(fast_k, 0.0))
                if v0 >= conflict_min and v0 >= vk + override_margin:
                    conflict = True
                    info["fast_conflict"] = {"k_fast": fast_k, "fast_conf": round(top, 5), "votes_0": round(v0, 3), "votes_k": round(vk, 3)}
            if not conflict:
                info.update({"k": k, "degrees": k * 90, "confidence": round(top, 5), "margin": round(margin, 5), "method": "classifier_fast"})
                return info, k

        # 2) 4-rotation TTA (batched; exact equivariance q[k] = mean_j p_j[(k+j)%4])
        prior = raw_probs
        if tta_on and self.orientation is not None:
            rots = [rotate_clockwise(img, j) for j in range(4)]
            pj = self.orientation.probabilities_batch(rots)
            prior = tta_average(pj)
            info["tta_probs"] = [round(float(p), 5) for p in prior]
        info["probs"] = [round(float(p), 5) for p in prior]
        order = np.argsort(prior)[::-1]
        tta_k = int(order[0])
        tta_conf = float(prior[tta_k])
        tta_margin = float(prior[tta_k] - prior[int(order[1])])
        if (
            tta_on
            and tta_conf >= float(ocfg.get("accept_prob", 0.80))
            and tta_margin >= float(ocfg.get("accept_margin", 0.30))
            and not info.get("fast_conflict")
        ):
            info.update(
                {
                    "k": tta_k,
                    "degrees": tta_k * 90,
                    "confidence": round(tta_conf, 5),
                    "margin": round(tta_margin, 5),
                    "method": "classifier_tta",
                }
            )
            return info, tta_k

        # 3) independent evidence, fused as log-odds with the TTA prior
        if evidence_on:
            # Evaluate the top candidates; when the TTA posterior is flat or
            # the fast path flagged a conflict, probe every near-tied rotation
            # so strong evidence for a third candidate is not missed.
            top_prob = float(prior[order[0]])
            if top_prob < 0.5:
                close = [int(i) for i in order if float(prior[i]) >= max(0.05, 0.5 * top_prob)]
                cands = list(dict.fromkeys(close[:4]))
            else:
                cands = [int(order[0]), int(order[1])]
            if info.get("fast_conflict") and 0 not in cands:
                # Always probe rotation 0 when the fast path detected cues
                # contradicting a confident non-zero prediction.
                cands.append(0)
            ev_report: dict[str, Any] = {}
            votes_total = np.zeros(4, dtype=np.float64)
            for cand in cands:
                info_c, extra = self._orientation_cues(img, cand, ocfg, prior)
                ev_report[str(cand)] = info_c
                for idx, val in extra.items():
                    votes_total[idx] += val
            e_k = int(np.argmax(votes_total))
            e_winner = float(votes_total[e_k])
            e_runner = float(np.sort(votes_total)[-2])
            info["evidence"] = ev_report
            info["evidence_votes"] = {str(i): round(float(votes_total[i]), 3) for i in range(4)}
            if e_k != tta_k and e_winner >= conflict_min and e_winner >= e_runner + override_margin:
                # Strong independent evidence overturns a confident classifier
                # (e.g. upside-down prediction on a verifiably upright photo).
                diff = e_winner - e_runner
                conf = float(min(0.97, 1.0 - 0.5 * math.exp(-diff)))
                others = (1.0 - conf) / 3.0
                probs = [others] * 4
                probs[e_k] = conf
                info["probs"] = [round(float(p), 5) for p in probs]
                info.update(
                    {
                        "k": e_k,
                        "degrees": e_k * 90,
                        "confidence": round(conf, 5),
                        "margin": round(conf - others, 5),
                        "method": "evidence_override",
                        "ambiguous": not (conf >= float(ocfg.get("accept_prob", 0.80))),
                    }
                )
                return info, e_k

            log_prior = np.log(np.clip(prior, 1e-4, 1.0))
            fused = self._softmax4(log_prior + votes_total)
            f_order = np.argsort(fused)[::-1]
            f_k = int(f_order[0])
            f_conf = float(fused[f_k])
            f_margin = float(fused[f_k] - float(fused[int(f_order[1])]))
            info["fused_probs"] = [round(float(p), 5) for p in fused]
            if f_k != tta_k and (float(votes_total[f_k]) < float(votes_total[tta_k]) + float(ocfg.get("evidence_flip_min", 0.60))):
                # Conflicting evidence: keep TTA top as provisional but ambiguous.
                info.update(
                    {
                        "k": tta_k,
                        "degrees": tta_k * 90,
                        "confidence": round(tta_conf, 5),
                        "margin": round(tta_margin, 5),
                        "method": "evidence_conflict",
                        "ambiguous": True,
                    }
                )
                return info, tta_k
            info["probs"] = [round(float(p), 5) for p in fused]
            if f_conf >= float(ocfg.get("accept_prob", 0.80)) and f_margin >= float(ocfg.get("ambiguous_margin", 0.20)):
                info.update(
                    {
                        "k": f_k,
                        "degrees": f_k * 90,
                        "confidence": round(f_conf, 5),
                        "margin": round(f_margin, 5),
                        "method": "evidence",
                        "ambiguous": False,
                    }
                )
                return info, f_k
            info.update(
                {
                    "k": f_k,
                    "degrees": f_k * 90,
                    "confidence": round(f_conf, 5),
                    "margin": round(f_margin, 5),
                    "method": "evidence_ambiguous",
                    "ambiguous": True,
                }
            )
            return info, f_k

        # 4) not decisive and evidence disabled: TTA top, ambiguous if weak
        ambiguous = bool(tta_conf < float(ocfg.get("accept_prob", 0.80)) or tta_margin < float(ocfg.get("ambiguous_margin", 0.20)))
        info.update(
            {
                "k": tta_k,
                "degrees": tta_k * 90,
                "confidence": round(tta_conf, 5),
                "margin": round(tta_margin, 5),
                "method": "classifier_tta_ambiguous" if ambiguous else "classifier_tta",
                "ambiguous": ambiguous,
            }
        )
        return info, tta_k

    # =============================================================== detection
    def _detection_score(self, dets: list[Detection]) -> float:
        by = {d.name: d for d in dets}
        score = 0.0
        for name in (DISPLAY_NAME, SERIAL_NAME):
            if name in by:
                score += 1.0 + 0.5 * float(by[name].conf)
        return score

    def _detect_with_rescue(
        self,
        img_up: np.ndarray,
        quality: dict[str, Any],
        conf: float | None = None,
    ) -> tuple[list[Detection], list[str], list[dict[str, Any]]]:
        assert self.detector is not None
        raw = self.cfg.raw
        dcfg = raw.get("detector", {})
        rescue_conf = float(dcfg.get("rescue_conf", 0.55))
        base_dets = self.detector.detect(img_up, conf_threshold=conf)
        trace: list[dict[str, Any]] = [
            {"stage": "raw", "ops": [], "detections": {d.name: round(float(d.conf), 4) for d in base_dets}}
        ]
        best_dets, best_score, best_ops = base_dets, self._detection_score(base_dets), []
        by = {d.name: d for d in base_dets}
        need_rescue = (
            DISPLAY_NAME not in by
            or by[DISPLAY_NAME].conf < rescue_conf
            or SERIAL_NAME not in by
        )

        # Optional fixed (unconditional, non-adaptive) enhancement pass. Used
        # for the raw-vs-fixed-vs-adaptive ablation; empty by default.
        fixed = list(dcfg.get("fixed_ops") or [])
        if fixed:
            try:
                filtered = _bgr3(apply_ops(img_up, fixed))
                dets_f = self.detector.detect(filtered, conf_threshold=conf)
                score_f = self._detection_score(dets_f)
                trace.append(
                    {
                        "stage": "fixed",
                        "ops": fixed,
                        "detections": {d.name: round(float(d.conf), 4) for d in dets_f},
                    }
                )
                if score_f > best_score + 0.08:
                    best_dets, best_score, best_ops = dets_f, score_f, list(fixed)
            except Exception as e:  # noqa: BLE001 - a bad fixed op must not kill the engine
                trace.append({"stage": "fixed", "ops": fixed, "error": f"{type(e).__name__}: {e}"})

        rescue = rescue_ops(quality, raw) if (dcfg.get("adaptive_rescue", True) and need_rescue) else None
        if rescue is not None:
            flag, ops = rescue
            filtered = _bgr3(apply_ops(img_up, ops))
            dets2 = self.detector.detect(filtered, conf_threshold=conf)
            score2 = self._detection_score(dets2)
            trace.append(
                {
                    "stage": f"rescue:{flag}",
                    "ops": list(ops),
                    "detections": {d.name: round(float(d.conf), 4) for d in dets2},
                }
            )
            if score2 > best_score + 0.08:
                best_dets, best_score, best_ops = dets2, score2, list(ops)
        return best_dets, best_ops, trace

    # ================================================================== display
    @staticmethod
    def _candidate_public(c: dict[str, Any]) -> dict[str, Any]:
        keep = (
            "raw_text",
            "digits",
            "text",
            "value_str",
            "value",
            "conf",
            "effective_conf",
            "method",
            "filters",
            "valid",
            "accepted",
            "min_conf",
            "grid",
        )
        return {k: c[k] for k in keep if k in c}

    def _read_display(self, img_up: np.ndarray, det: Detection | None, debug_crops: dict[str, np.ndarray]) -> dict[str, Any]:
        assert self.ocr is not None
        raw = self.cfg.raw
        ocfg = raw.get("ocr", {}).get("display", {})
        vcfg = raw.get("validation", {})
        dp = int(vcfg.get("decimal_places", 3))
        min_d = int(vcfg.get("display_min_digits", 7))
        max_d = int(vcfg.get("display_max_digits", 8))
        min_conf = float(ocfg.get("min_conf", 0.70))
        fb_min = float(ocfg.get("fallback_min_conf", 0.88))
        # Mechanical 8-wheel windows: accepting a 7-digit read would silently
        # shift the decimal point by 10x when a wheel (often the last red one)
        # was dropped, so only full-width reads can be accepted; short reads
        # stay provisional low_confidence candidates.
        req_d = int(ocfg.get("required_digits", 8))

        base: dict[str, Any] = {
            "status": "missing",
            "box": None,
            "box_norm": None,
            "det_conf": None,
            "raw_text": "",
            "digits": "",
            "text": "",
            "value_str": "",
            "value": None,
            "ocr_conf": 0.0,
            "effective_conf": 0.0,
            "method": None,
            "filters": [],
            "accepted": False,
            "valid": False,
            "candidates": [],
            "wheels": [],
            "last_wheel_estimated": False,
            "transition_slots": 0,
            "carry_ok": None,
            "split": False,
            "used_cnn": False,
        }
        if det is None:
            return base

        x1, y1, x2, y2 = det.xyxy
        h, w = img_up.shape[:2]
        base.update(
            {
                "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "box_norm": [round(x1 / w, 6), round(y1 / h, 6), round(x2 / w, 6), round(y2 / h, 6)],
                "det_conf": round(float(det.conf), 4),
            }
        )
        cpad = raw.get("crop", {})
        tight = padded_crop(img_up, det.xyxy, 0.0, 0.0, kind="display_tight")
        padded = padded_crop(
            img_up,
            det.xyxy,
            float(cpad.get("display_pad_x", 0.10)),
            float(cpad.get("display_pad_y", 0.10)),
            kind="display_padded",
        )
        debug_crops["display_tight"] = tight.image
        debug_crops["display_padded"] = padded.image
        tight_q = analyze_quality(tight.image, raw.get("quality", {}))
        base["crop_quality"] = {"overall": tight_q["overall"], "flags": list(tight_q["flags"])}

        candidates: list[dict[str, Any]] = []
        mech_candidate: dict[str, Any] | None = None

        # ---- (a) mechanical wheel slots (primary for counter windows) --------
        mech_cfg = ocfg.get("mechanical", {})
        if mech_cfg.get("enabled", True) and tight.image.size:
            mech = self.ocr.read_mechanical_display(tight.image)
            all_valid = bool(mech.get("all_valid"))
            raw_digits = str(mech.get("digits", ""))
            conf = float(mech.get("mean_conf", 0.0))
            min_slot = float(mech.get("min_conf", 0.0))
            if all_valid:
                cd = clean_display(raw_digits, dp, min_d, max_d)
                valid = bool(cd["valid"])
                digits = cd["digits"]
                value_str, value = cd["value_str"], cd["value"]
                penalty = float(cd["penalty"])
            else:
                valid = False
                digits = raw_digits
                value_str, value, penalty = "", None, 1.0
            eff = conf * penalty if valid else conf * 0.5
            used = list(mech.get("variants_used", []))
            filters = ["raw"] + used if used else ["raw"]
            mech_candidate = {
                "raw_text": raw_digits,
                "digits": digits,
                "text": value_str if value_str else digits,
                "value_str": value_str,
                "value": value,
                "conf": _round(conf),
                "effective_conf": _round(eff),
                "method": "mechanical_slots",
                "filters": filters,
                "valid": bool(valid),
                "accepted": False,
                "min_conf": _round(min_slot),
                "grid": mech.get("grid"),
                "wheels": list(mech.get("wheels", [])),
                "last_wheel_estimated": bool(mech.get("last_wheel_estimated", False)),
                "transition_slots": int(mech.get("transition_slots", 0)),
                "carry_ok": mech.get("carry_ok"),
                "split": bool(mech.get("split", False)),
                "used_cnn": bool(mech.get("used_cnn", False)),
            }
            accepted = bool(mech.get("accepted")) and valid and len(digits) == req_d and eff >= min_conf
            mech_candidate["accepted"] = accepted
            candidates.append(mech_candidate)
            if accepted:
                return self._finalize_display(base, candidates, mech_candidate)

        # ---- (b) whole-line fallback (printed/electronic or unusual windows) --
        # Bounded cost: rec-only on tight (raw + at most a couple cheap
        # variants); padded only when tight produced no accepted candidate and
        # no valid candidate; full det+rec only as a last resort when no valid
        # candidate exists at all.
        if ocfg.get("line_fallback", True):
            crop_map = {"tight": tight.image, "padded": padded.image}
            line_variants: list[tuple[str, list[str]]] = [("raw", [])]
            if ocfg.get("line_variants", True):
                for _fname, ops in crop_variant_ops(tight_q, raw, "display")[:1]:
                    line_variants.append(("variant", list(ops)))
            max_crops = int(ocfg.get("line_max_crops", 2))
            for cname in list(ocfg.get("line_crops", ["tight", "padded"]))[:max_crops]:
                cimg = crop_map.get(cname)
                if cimg is None:
                    continue
                if cname == "padded" and any(c.get("valid") for c in candidates):
                    break
                for _vlabel, ops in line_variants:
                    try:
                        proc = _bgr3(apply_ops(cimg, ops)) if ops else _bgr3(cimg)
                    except Exception:
                        continue
                    if ocfg.get("use_rec_only", True):
                        text, conf = self.ocr.recognize_rec(proc)
                        if text:
                            cd = clean_display(text, dp, min_d, max_d)
                            valid = bool(cd["valid"])
                            eff = float(conf) * float(cd["penalty"]) if valid else float(conf) * 0.5
                            # Only the unfiltered whole-line read may be accepted.
                            # Filtered variants are kept as provisional candidates
                            # because they can hallucinate plausible red-wheel digits
                            # (observed on calibration crops at high confidence).
                            accepted = bool(valid and len(cd["digits"]) == req_d and eff >= fb_min and not ops)
                            cand = {
                                "raw_text": text,
                                "digits": cd["digits"],
                                "text": cd["value_str"] if valid else cd["digits"],
                                "value_str": cd["value_str"] if valid else "",
                                "value": cd["value"] if valid else None,
                                "conf": _round(conf),
                                "effective_conf": _round(eff),
                                "method": f"rec_only:{cname}",
                                "filters": list(ops) if ops else ["raw"],
                                "valid": valid,
                                "accepted": accepted,
                            }
                            candidates.append(cand)
                    if any(c.get("accepted") for c in candidates):
                        break
                if any(c.get("accepted") for c in candidates):
                    break

            # Full det+rec last resort: only when no valid candidate exists yet
            # and only on raw crops (tight, then padded at most).
            if (
                ocfg.get("det_rec_fallback", True)
                and not any(c.get("valid") for c in candidates)
            ):
                for cname in list(ocfg.get("line_crops", ["tight", "padded"]))[:max_crops]:
                    cimg = crop_map.get(cname)
                    if cimg is None:
                        continue
                    lines = self.ocr.recognize_lines(_bgr3(cimg))
                    if lines:
                        text = "".join(str(l["text"]) for l in lines)
                        conf = float(np.mean([l["conf"] for l in lines]))
                        cd = clean_display(text, dp, min_d, max_d)
                        valid = bool(cd["valid"])
                        eff = float(conf) * float(cd["penalty"]) if valid else float(conf) * 0.5
                        cand = {
                            "raw_text": text,
                            "digits": cd["digits"],
                            "text": cd["value_str"] if valid else cd["digits"],
                            "value_str": cd["value_str"] if valid else "",
                            "value": cd["value"] if valid else None,
                            "conf": _round(conf),
                            "effective_conf": _round(eff),
                            "method": f"det_rec:{cname}",
                            "filters": ["raw"],
                            "lines": [l["text"] for l in lines],
                            "valid": valid,
                            "accepted": bool(valid and len(cd["digits"]) == req_d and eff >= fb_min),
                        }
                        candidates.append(cand)
                    if any(c.get("accepted") for c in candidates):
                        break

        # ---- (c) choose: accepted > valid provisional > best mechanical ------
        accepted_cands = [c for c in candidates if c.get("accepted")]
        if accepted_cands:
            best = max(accepted_cands, key=lambda c: float(c.get("effective_conf", 0.0)))
            return self._finalize_display(base, candidates, best)
        valid_cands = [c for c in candidates if c.get("valid")]
        if mech_candidate is not None and mech_candidate.get("valid"):
            best = mech_candidate
        elif valid_cands:
            best = max(valid_cands, key=lambda c: float(c.get("effective_conf", 0.0)))
        elif candidates:
            best = max(candidates, key=lambda c: float(c.get("effective_conf", 0.0)))
        else:
            return base
        return self._finalize_display(base, candidates, best)

    def _finalize_display(self, base: dict[str, Any], candidates: list[dict[str, Any]], best: dict[str, Any]) -> dict[str, Any]:
        accepted = bool(best.get("accepted", False))
        digits = best.get("digits", "") or ""
        req_d = int(self.cfg.raw.get("ocr", {}).get("display", {}).get("required_digits", 8))
        if len(digits) != req_d:
            accepted = False
        # Only publish the numeric reading once accepted; unaccepted results
        # keep the normalized digit string in ``digits``/``candidates`` while
        # ``value_str``/``value`` stay empty/None and status is low_confidence.
        value_str = best.get("value_str", "") if accepted else ""
        base.update(
            {
                "raw_text": best.get("raw_text", ""),
                "digits": digits,
                "text": value_str if accepted else digits,
                "value_str": value_str,
                "value": best.get("value", None) if accepted else None,
                "ocr_conf": _round(best.get("conf", 0.0)),
                "effective_conf": _round(best.get("effective_conf", 0.0)),
                "method": best.get("method"),
                "filters": list(best.get("filters", [])),
                "accepted": accepted,
                "valid": bool(best.get("valid", False)),
                "candidates": [
                    self._candidate_public(c)
                    for c in sorted(
                        candidates,
                        key=lambda c: (bool(c.get("accepted")), bool(c.get("valid")), float(c.get("effective_conf", 0.0))),
                        reverse=True,
                    )[:5]
                ],
            }
        )
        if best.get("grid") is not None:
            base["slot_grid"] = best["grid"]
            base["min_slot_conf"] = best.get("min_conf")
        base["wheels"] = list(best.get("wheels", []))
        base["last_wheel_estimated"] = bool(best.get("last_wheel_estimated", False))
        base["transition_slots"] = int(best.get("transition_slots", 0))
        base["carry_ok"] = best.get("carry_ok")
        base["split"] = bool(best.get("split", False))
        base["used_cnn"] = bool(best.get("used_cnn", False))
        base["status"] = "ok" if accepted else "low_confidence"
        return base

    # =================================================================== serial
    def _read_serial(self, img_up: np.ndarray, det: Detection | None, debug_crops: dict[str, np.ndarray]) -> dict[str, Any]:
        assert self.ocr is not None
        raw = self.cfg.raw
        ocfg = raw.get("ocr", {}).get("serial", {})
        min_conf = float(ocfg.get("min_conf", 0.80))
        min_d, max_d = int(ocfg.get("min_digits", 8)), int(ocfg.get("max_digits", 16))
        upscale_min_h = int(ocfg.get("upscale_min_height", 72))
        max_up = float(ocfg.get("max_upscale", 3.0))
        base: dict[str, Any] = {
            "status": "missing",
            "box": None,
            "box_norm": None,
            "det_conf": None,
            "raw_text": "",
            "text": "",
            "digits": "",
            "value_str": "",
            "value": None,
            "ocr_conf": 0.0,
            "effective_conf": 0.0,
            "method": None,
            "filters": [],
            "accepted": False,
            "valid": False,
            "candidates": [],
        }
        if det is None:
            return base
        x1, y1, x2, y2 = det.xyxy
        h, w = img_up.shape[:2]
        base.update(
            {
                "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "box_norm": [round(x1 / w, 6), round(y1 / h, 6), round(x2 / w, 6), round(y2 / h, 6)],
                "det_conf": round(float(det.conf), 4),
                "box_height_px": round(float(y2 - y1), 2),
            }
        )
        cpad = raw.get("crop", {})
        crop = padded_crop(
            img_up,
            det.xyxy,
            float(cpad.get("serial_pad_x", 0.12)),
            float(cpad.get("serial_pad_y", 0.30)),
            kind="serial",
        )
        debug_crops["serial_padded"] = crop.image
        crop_q = analyze_quality(crop.image, raw.get("quality", {}))
        base["crop_quality"] = {
            "overall": crop_q["overall"],
            "flags": list(crop_q["flags"]),
            "height": int(crop.image.shape[0]),
            "width": int(crop.image.shape[1]),
        }

        variants: list[tuple[str, list[str]]] = [("raw", [])]
        for entry in list(ocfg.get("fixed_ops") or []):
            ops = list(entry) if isinstance(entry, (list, tuple)) else [str(entry)]
            variants.append(("fixed", ops))
        if ocfg.get("crop_variants", True):
            variants += crop_variant_ops(crop_q, raw, "serial")
        seen: set[tuple[str, ...]] = {()}
        candidates: list[dict[str, Any]] = []
        for _vname, ops in variants:
            if tuple(ops) in seen:
                continue
            seen.add(tuple(ops))
            try:
                proc = _bgr3(apply_ops(crop.image, ops)) if ops else _bgr3(crop.image)
            except Exception:
                continue
            applied = list(ops) if ops else ["raw"]
            proc, factor = upscale_to_min_side(proc, upscale_min_h, max_up)
            if factor > 1.01:
                applied = applied + [f"upscale:{factor:.2f}"]
            text, conf = self.ocr.recognize_rec(proc)
            if not text:
                continue
            cs = clean_serial(text, min_d, max_d)
            valid = bool(cs["valid"])
            eff = float(conf) * float(cs["penalty"]) if valid else float(conf) * 0.4
            accepted = bool(valid and eff >= min_conf)
            cand = {
                "raw_text": text,
                "text": cs["text"] if valid else text,
                "digits": cs["text"],
                "value_str": cs["text"] if valid else "",
                "value": int(cs["text"]) if accepted and cs["text"] else None,
                "conf": _round(conf),
                "effective_conf": _round(eff),
                "valid": valid,
                "accepted": accepted,
                "method": "rec_only",
                "filters": applied,
            }
            candidates.append(cand)
            if valid and eff >= min_conf + 0.08 and (not ops or factor <= 1.01):
                # Strong result on raw/fixed: adaptive variants add little.
                if not ops or _vname == "fixed":
                    break
        if not candidates:
            return base
        accepted_cands = [c for c in candidates if c["accepted"]]
        if accepted_cands:
            best = max(accepted_cands, key=lambda c: float(c["effective_conf"]))
        else:
            valid_cands = [c for c in candidates if c["valid"]]
            if valid_cands:
                best = max(valid_cands, key=lambda c: float(c["effective_conf"]))
            else:
                best = max(candidates, key=lambda c: float(c["effective_conf"]))
        base.update(
            {
                "raw_text": best["raw_text"],
                "text": best["text"],
                "digits": best["digits"],
                "value_str": best["value_str"] if best["accepted"] else "",
                "value": best["value"] if best["accepted"] else None,
                "ocr_conf": best["conf"],
                "effective_conf": best["effective_conf"],
                "method": best["method"],
                "filters": best["filters"],
                "accepted": bool(best["accepted"]),
                "valid": bool(best["valid"]),
                "candidates": [
                    self._candidate_public(c)
                    for c in sorted(
                        candidates,
                        key=lambda c: (not c["valid"], -float(c["effective_conf"])),
                    )[:4]
                ],
            }
        )
        base["status"] = "ok" if bool(best["accepted"]) else "low_confidence"
        return base

    # ================================================================== helpers
    def _versions(self) -> dict[str, Any]:
        raw = self.cfg.raw
        return {
            "engine": str(raw.get("engine", {}).get("version", "1.0.0")),
            "schema": SCHEMA_VERSION,
            "detector": "v3_960_one2many_onnx",
            "ocr": "PP-OCRv5_mobile_det+en_rec_onnx",
            "ocr_rec_only": "PP-OCRv5_en_rec_mobile_onnx",
            "orientation": "orientation_4class_onnx" if (self.orientation and self.orientation.available) else "unavailable",
            "slot_cnn": "slot_digit_cnn_onnx" if (self.ocr is not None and getattr(self.ocr, "slot_cnn", None) is not None and self.ocr.slot_cnn.available) else "unavailable",
            "config_sha256_12": self._config_hash,
        }

    def _dump_debug(
        self,
        debug_dir: str | Path,
        img_up: np.ndarray,
        dets: dict[str, Detection],
        crops: dict[str, np.ndarray],
        result: dict[str, Any],
    ) -> dict[str, Any]:
        d = Path(debug_dir)
        d.mkdir(parents=True, exist_ok=True)
        stem = Path(str(result.get("source", "image"))).stem or "image"
        paths: dict[str, str] = {}
        vis = img_up.copy()
        for name, det in dets.items():
            x1, y1, x2, y2 = [int(round(v)) for v in det.xyxy]
            color = (0, 165, 255) if name == DISPLAY_NAME else (255, 0, 0)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis, f"{name} {det.conf:.2f}", (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        p = d / f"{stem}_annotated.jpg"
        cv2.imwrite(str(p), vis)
        paths["annotated"] = str(p)
        for name, cimg in crops.items():
            p = d / f"{stem}_{name}.jpg"
            cv2.imwrite(str(p), cimg)
            paths[name] = str(p)
        return paths
