"""PaddleOCR (PP-OCR mobile) ONNX inference wrapper used by the engine.

The models are the official PaddleOCR PP-OCRv5 mobile detector and English
recogniser converted to ONNX by the RapidOCR project. Inference runs through
ONNX Runtime only (no PaddlePaddle/Python in the mobile target).

- Serial: single-line recogniser (detector disabled) on the padded crop.
- Display: mechanical-wheel slot reader (per-wheel recogniser) plus a
  general det+rec fallback for unusual / printed displays.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .mechanical import (
    aggregate_probe_distributions,
    apply_carry_constraint,
    compute_display_acceptance,
    decide_wheel,
    empty_wheel,
)
from .preprocess import apply_ops
from .slot_cnn import SlotDigitCnn


def _bgr3(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(img, dtype=np.uint8)


def _digit1(text: str) -> tuple[str, bool]:
    """Keep a single digit from a wheel-slot recognition result."""
    cleaned = []
    for ch in (text or "").strip():
        if ch.isdigit():
            cleaned.append(ch)
        elif ch in {"O", "o", "Q", "D", "C", "c"}:
            cleaned.append("0")
        elif ch in {"I", "l", "|", "i", "]"}:
            cleaned.append("1")
        elif ch in {"Z", "z"}:
            cleaned.append("2")
        elif ch in {"S", "s"}:
            cleaned.append("5")
        elif ch in {"B"}:
            cleaned.append("8")
        elif ch in {"G", "b"}:
            cleaned.append("6")
        elif ch in {"T"}:
            cleaned.append("7")
    s = "".join(cleaned)
    if len(s) == 1:
        return s, True
    return "", False


class PaddleOcrOnnx:
    def __init__(
        self,
        det_model: str | Path,
        rec_model: str | Path,
        cls_model: str | Path | None = None,
        slot_cnn_model: str | Path | None = None,
        intra_threads: int = 0,
        ocr_cfg: dict[str, Any] | None = None,
    ) -> None:
        from rapidocr import RapidOCR
        from rapidocr.utils.typings import LangDet, LangRec, OCRVersion, ModelType

        self.det_model = str(det_model)
        self.rec_model = str(rec_model)
        self.cls_model = str(cls_model) if cls_model else None
        self._cls = None
        self._intra = -1
        self.ocr_cfg = ocr_cfg or {}
        for p in (det_model, rec_model):
            if not Path(p).exists():
                raise FileNotFoundError(f"OCR model not found: {p}")

        thread_cfg = int(intra_threads) if intra_threads else -1
        self._intra = thread_cfg
        self.slot_cnn = SlotDigitCnn(slot_cnn_model, intra_threads=thread_cfg) if slot_cnn_model else None
        self._rec = RapidOCR(
            params={
                "Rec.model_path": self.rec_model,
                "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.model_type": ModelType.MOBILE,
                "Rec.lang_type": LangRec.EN,
                "Rec.rec_batch_num": 1,
                "Global.use_det": False,
                "Global.use_cls": False,
                "Global.use_rec": True,
                "Global.use_preprocess_img": False,
                "Global.log_level": "warning",
                "EngineConfig.onnxruntime.intra_op_num_threads": thread_cfg,
            }
        )
        self._det_rec = RapidOCR(
            params={
                "Det.model_path": self.det_model,
                "Det.ocr_version": OCRVersion.PPOCRV5,
                "Det.model_type": ModelType.MOBILE,
                "Det.lang_type": LangDet.CH,
                "Det.limit_side_len": 736,
                "Det.box_thresh": 0.5,
                "Rec.model_path": self.rec_model,
                "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.model_type": ModelType.MOBILE,
                "Rec.lang_type": LangRec.EN,
                "Rec.rec_batch_num": 6,
                "Global.use_det": True,
                "Global.use_cls": False,
                "Global.use_rec": True,
                "Global.log_level": "warning",
                "EngineConfig.onnxruntime.intra_op_num_threads": thread_cfg,
            }
        )

    # ------------------------------------------------------------ public OCR
    def recognize_rec(self, crop: np.ndarray) -> tuple[str, float]:
        """Single-line recognition (detector off). Returns (text, confidence)."""
        img = _bgr3(crop)
        if img.shape[0] < 2 or img.shape[1] < 2:
            return "", 0.0
        try:
            res = self._rec(img)
        except Exception:
            return "", 0.0
        txts = getattr(res, "txts", None) or ()
        scores = getattr(res, "scores", None) or ()
        if not txts:
            return "", 0.0
        return str(txts[0] or ""), float(scores[0]) if len(scores) else 0.0

    def recognize_lines(self, crop: np.ndarray) -> list[dict[str, Any]]:
        """Full det+rec on an image region. Returns a reading-order line list."""
        img = _bgr3(crop)
        if img.shape[0] < 8 or img.shape[1] < 8:
            return []
        try:
            res = self._det_rec(img)
        except Exception:
            return []
        txts = getattr(res, "txts", None) or ()
        scores = getattr(res, "scores", None) or ()
        boxes = getattr(res, "boxes", None)
        lines: list[dict[str, Any]] = []
        for i, (t, s) in enumerate(zip(txts, scores)):
            box = boxes[i].tolist() if boxes is not None and i < len(boxes) else None
            lines.append({"text": str(t or ""), "conf": float(s), "box": box})
        return lines


    # ---------------------------------------------------- text-line cls (0/180)
    def recognize_textline_cls(self, crop: np.ndarray) -> dict[str, Any]:
        """PaddleOCR 0/180 text-line orientation classifier (ppocr_cls_mobile).

        Returns {"available", "label": "0"|"180", "conf"}.  Callers must only
        use it on upscaled text-line crops (~50 px high or more) whose aspect
        is horizontal; on tiny or sideways crops the verdict is unreliable.
        """
        if not getattr(self, "cls_model", None) or not Path(self.cls_model).exists():
            return {"available": False, "label": "", "conf": 0.0}
        img = _bgr3(crop)
        if img.shape[0] < 8 or img.shape[1] < 16:
            return {"available": False, "label": "", "conf": 0.0}
        try:
            if getattr(self, "_cls", None) is None:
                from rapidocr import RapidOCR

                self._cls = RapidOCR(
                    params={
                        "Cls.model_path": self.cls_model,
                        "Global.use_det": False,
                        "Global.use_rec": False,
                        "Global.use_cls": True,
                        "Global.log_level": "error",
                        "EngineConfig.onnxruntime.intra_op_num_threads": getattr(self, "_intra", -1),
                    }
                )
            res = self._cls(img, use_det=False, use_cls=True, use_rec=False)
            cls_res = getattr(res, "cls_res", None) or []
            if not cls_res:
                return {"available": False, "label": "", "conf": 0.0}
            label, conf = cls_res[0][0], float(cls_res[0][1])
            return {"available": True, "label": str(label), "conf": conf}
        except Exception:
            return {"available": False, "label": "", "conf": 0.0}

    # ----------------------------------------------------- mechanical display
    @staticmethod
    def _ops_from_variant(variant: str) -> list[str]:
        return [op for op in str(variant).split("|") if op and op != "raw"]

    def _slot_raw(
        self,
        slot_img: np.ndarray,
        apply_ops_fn: Callable[[np.ndarray, list[str]], np.ndarray] = apply_ops,
    ) -> dict[str, Any]:
        """Recognise one wheel slot with the raw crop (PP-OCR verifier)."""
        text, conf = self.recognize_rec(slot_img)
        digit, exact = _digit1(text)
        return {
            "text": digit if exact else "",
            "valid": bool(exact and text.strip() != ""),
            "conf": round(float(conf if exact else 0.0), 4),
            "ocr_conf": round(float(conf), 4),
            "raw_text": text,
            "variant": "raw",
        }

    def _slot_refine(
        self,
        slot_img: np.ndarray,
        raw_slot: dict[str, Any],
        variants: list[str],
        skip_conf: float,
        apply_ops_fn: Callable[[np.ndarray, list[str]], np.ndarray] = apply_ops,
    ) -> dict[str, Any]:
        """Try enhancement variants for a slot that was weak/invalid on raw."""
        best = dict(raw_slot)
        if best["valid"] and best["conf"] >= skip_conf:
            return best
        for variant in variants:
            ops = self._ops_from_variant(variant)
            if not ops:
                continue
            try:
                proc = apply_ops_fn(slot_img, ops)
            except Exception:
                continue
            if proc.ndim == 2:
                proc = cv2.cvtColor(proc, cv2.COLOR_GRAY2BGR)
            text, conf = self.recognize_rec(np.ascontiguousarray(proc))
            digit, exact = _digit1(text)
            eff = float(conf if exact else 0.0)
            if eff > best["conf"]:
                best = {
                    "text": digit if exact else "",
                    "valid": bool(exact and text.strip() != ""),
                    "conf": round(eff, 4),
                    "ocr_conf": round(float(conf), 4),
                    "raw_text": text,
                    "variant": variant,
                }
        return best

    @staticmethod
    def _wheel_public(w: dict[str, Any]) -> dict[str, Any]:
        keep = (
            "index",
            "state",
            "digit",
            "resolved",
            "conf",
            "state_conf",
            "digit_conf",
            "pair_conf",
            "lower",
            "upper",
            "pair",
            "carry_ok",
            "last_wheel_estimated",
            "split",
            "realigned",
            "reason",
            "ocr_digit",
            "ocr_conf",
            "ocr_verified",
            "probes",
            "state_probs",
        )
        return {k: w[k] for k in keep if k in w}

    @staticmethod
    def _empty_wheel(i: int, reason: str = "no_crop") -> dict[str, Any]:
        return empty_wheel(i, reason)

    def _read_mechanical_display_ocr(
        self,
        img: np.ndarray,
        *,
        n: int,
        y0: int,
        y1: int,
        width_frac: float,
        pad: int,
        x_starts: list[float],
        spans: list[float],
        top_k: int,
        variants: list[str],
        fixed_variants: list[str],
        skip_conf: float,
        accept_mean: float,
        accept_min: float,
        apply_ops_fn: Callable[[np.ndarray, list[str]], np.ndarray],
    ) -> dict[str, Any]:
        """PP-OCR-only path used for the raw/fixed ablations (no slot CNN)."""
        h, w = img.shape[:2]

        def slot_crop(x_start: float, span: float, i: int, padded: bool = True) -> np.ndarray | None:
            pitch = span / float(n)
            sw = pitch * width_frac
            cx = x_start + pitch * (i + 0.5)
            sx1 = max(0, int(round((cx - sw / 2.0) * w)))
            sx2 = min(w, int(round((cx + sw / 2.0) * w)))
            if sx2 - sx1 < 3:
                return None
            slot = np.ascontiguousarray(img[y0:y1, sx1:sx2])
            if padded and pad > 0:
                slot = cv2.copyMakeBorder(slot, 0, 0, pad, pad, cv2.BORDER_REPLICATE)
            return np.ascontiguousarray(slot)

        def ocr_grid(x_start: float, span: float) -> dict[str, Any]:
            slots: list[dict[str, Any]] = []
            for i in range(n):
                slot = slot_crop(x_start, span, i, padded=True)
                if slot is None:
                    slots.append({"text": "", "valid": False, "conf": 0.0, "ocr_conf": 0.0, "raw_text": "", "variant": "none"})
                    continue
                best_slot = self._slot_raw(slot, apply_ops_fn)
                for fv in fixed_variants:
                    fops = self._ops_from_variant(fv)
                    if not fops:
                        continue
                    try:
                        proc = apply_ops_fn(slot, fops)
                    except Exception:
                        continue
                    if proc.ndim == 2:
                        proc = cv2.cvtColor(proc, cv2.COLOR_GRAY2BGR)
                    text, conf = self.recognize_rec(np.ascontiguousarray(proc))
                    digit, exact = _digit1(text)
                    eff = float(conf if exact else 0.0)
                    if eff > best_slot["conf"]:
                        best_slot = {
                            "text": digit if exact else "",
                            "valid": bool(exact and text.strip() != ""),
                            "conf": round(eff, 4),
                            "ocr_conf": round(float(conf), 4),
                            "raw_text": text,
                            "variant": fv,
                        }
                slots.append(best_slot)
            confs = np.array([s["conf"] for s in slots], dtype=np.float64)
            valid_count = sum(1 for s in slots if s["valid"])
            mean_conf = float(confs.mean()) if confs.size else 0.0
            min_conf = float(confs.min()) if confs.size else 0.0
            return {
                "x_start": x_start,
                "span": span,
                "slots": slots,
                "mean_conf": mean_conf,
                "min_conf": min_conf,
                "score": mean_conf + 0.5 * min_conf,
                "valid_count": valid_count,
            }

        grids = [(xs, sp) for sp in spans for xs in x_starts]
        coarse = [ocr_grid(xs, sp) for xs, sp in grids]
        coarse.sort(key=lambda c: (c["score"], c["valid_count"]), reverse=True)
        top = coarse[:top_k]
        refined: list[dict[str, Any]] = []
        for entry in top:
            x_start, span = entry["x_start"], entry["span"]
            slots: list[dict[str, Any]] = []
            for i in range(n):
                base_slot = entry["slots"][i]
                if base_slot["valid"] and base_slot["conf"] >= skip_conf:
                    slots.append(dict(base_slot))
                    continue
                slot = slot_crop(x_start, span, i, padded=True)
                if slot is None:
                    slots.append(dict(base_slot))
                else:
                    slots.append(self._slot_refine(slot, base_slot, variants, skip_conf, apply_ops_fn))
            confs = np.array([s["conf"] for s in slots], dtype=np.float64)
            valid_count = sum(1 for s in slots if s["valid"])
            all_valid = valid_count == n
            mean_conf = float(confs.mean()) if confs.size else 0.0
            min_conf = float(confs.min()) if confs.size else 0.0
            digits = "".join(s["text"] if s["valid"] else "?" for s in slots)
            used_variants = sorted({s["variant"] for s in slots if s.get("variant") and s["variant"] != "raw"})
            refined.append(
                {
                    "digits": digits,
                    "all_valid": bool(all_valid),
                    "valid_count": int(valid_count),
                    "mean_conf": round(mean_conf, 4),
                    "min_conf": round(min_conf, 4),
                    "score": round(mean_conf + 0.5 * min_conf, 4),
                    "slots": slots,
                    "grid": [x_start, span],
                    "variants_used": used_variants,
                }
            )
        refined.sort(key=lambda c: (c["all_valid"], c["valid_count"], c["score"]), reverse=True)
        best = dict(refined[0])
        wheels: list[dict[str, Any]] = []
        for i, s in enumerate(best["slots"]):
            valid = bool(s.get("valid"))
            ocf = float(s.get("ocr_conf", 0.0))
            wheels.append(
                {
                    "index": i,
                    "state": "aligned" if valid else "unreadable",
                    "digit": s["text"] if valid else "",
                    "resolved": "aligned" if valid else "unresolved",
                    "conf": float(s["conf"]) if valid else 0.0,
                    "state_conf": 1.0 if valid else 0.0,
                    "digit_conf": float(s["conf"]) if valid else 0.0,
                    "pair_conf": 0.0,
                    "lower": None,
                    "upper": None,
                    "pair": None,
                    "carry_ok": None,
                    "last_wheel_estimated": False,
                    "split": False,
                    "realigned": None,
                    "reason": "ocr" if valid else "ocr_invalid",
                    "ocr_digit": s["text"] if valid else "",
                    "ocr_conf": round(ocf, 4),
                    "ocr_verified": "agree" if valid else "none",
                    "probes": 1,
                    "state_probs": [1.0, 0.0, 0.0] if valid else [0.0, 0.0, 1.0],
                }
            )
        all_valid = bool(best["all_valid"])
        accepted = bool(all_valid and best["mean_conf"] >= accept_mean and best["min_conf"] >= accept_min)
        return {
            "digits": best["digits"],
            "all_valid": all_valid,
            "resolved_all": all_valid,
            "valid_count": int(best["valid_count"]),
            "mean_conf": round(float(best["mean_conf"]), 4),
            "min_conf": round(float(best["min_conf"]), 4),
            "score": round(float(best["score"]), 4),
            "slots": best["slots"],
            "wheels": wheels,
            "grid": best["grid"],
            "variants_used": best["variants_used"],
            "accepted": accepted,
            "method": "mechanical_slots_ocr",
            "last_wheel_estimated": False,
            "carry_ok": True,
            "split": False,
            "used_cnn": False,
            "coarse_top": [
                {"grid": [c["x_start"], c["span"]], "raw_score": round(c["score"], 4), "raw_valid": c["valid_count"]}
                for c in top
            ],
        }

    def read_mechanical_display(
        self,
        tight_crop: np.ndarray,
        apply_ops_fn: Callable[[np.ndarray, list[str]], np.ndarray] = apply_ops,
    ) -> dict[str, Any]:
        """Read a mechanical-wheel display as fixed digit slots (slot-CNN v2).

        The multi-head slot CNN is the primary reader.  For each top coarse
        grid every slot is probed on the raw crop and, when not confidently
        aligned, on enhancement variants and a small local (dx, dy) geometry
        grid.  Calibrated state/digit/pair probabilities are averaged across
        raw+variants; PP-OCR acts only as a verifier.  A transition is
        resolved to its lower digit only when the state and pair gates pass
        and (for non-last wheels) the carry constraint holds.  An unreadable
        last wheel contributes 0 with ``last_wheel_estimated=True``; an
        unreadable wheel in any other slot prevents acceptance.
        """
        mech = self.ocr_cfg.get("display", {}).get("mechanical", {})
        n = int(mech.get("slots", 8))
        y0f, y1f = float(mech.get("y_start", 0.14)), float(mech.get("y_end", 0.86))
        width_frac = float(mech.get("slot_width_frac", 0.92))
        pad = int(mech.get("border_pad", 8))
        x_starts = [float(x) for x in mech.get("x_starts", [0.05, 0.065, 0.08, 0.095])]
        spans = [float(x) for x in mech.get("spans", [0.84, 0.88, 0.92])]
        top_k = max(1, int(mech.get("top_k", 3)))
        variants = list(mech.get("slot_variants", ["clahe:2.0", "gamma:0.55", "gamma:0.55|clahe:2.0", "clahe:3.0"]))
        fixed_variants = list(mech.get("fixed_variants", []))
        skip_conf = float(mech.get("skip_variant_if_conf", 0.88))
        accept_mean = float(mech.get("accept_mean_conf", 0.83))
        accept_min = float(mech.get("accept_min_conf", 0.55))

        tcfg = mech.get("transition", {}) if isinstance(mech.get("transition", {}), dict) else {}
        align_fast_state = float(tcfg.get("align_fast_state", 0.80))
        align_fast_digit = float(tcfg.get("align_fast_digit", 0.70))
        align_state_min = float(tcfg.get("align_state_min", 0.55))
        align_digit_min = float(tcfg.get("align_digit_min", 0.40))
        trans_state_min = float(tcfg.get("trans_state_min", 0.55))
        pair_min = float(tcfg.get("pair_min", 0.60))
        unreadable_state_min = float(tcfg.get("unreadable_state_min", 0.55))
        split_share = float(tcfg.get("split_share_min", 0.25))
        split_probe_conf = float(tcfg.get("split_probe_conf", 0.65))
        split_vote_share = float(tcfg.get("split_vote_share_min", 0.20))
        carry_check = bool(tcfg.get("carry_check", True))
        last_unreadable_as_zero = bool(tcfg.get("last_unreadable_as_zero", True))
        ocr_veto_conf = float(tcfg.get("ocr_veto_conf", 0.90))
        ocr_penalty = float(tcfg.get("ocr_disagree_penalty", 0.75))
        ocr_verify_variants = bool(tcfg.get("ocr_verify_variants", True))

        pcfg = mech.get("phase_search", {}) if isinstance(mech.get("phase_search", {}), dict) else {}
        phase_enabled = bool(pcfg.get("enabled", True))
        dx_fracs = [float(x) for x in pcfg.get("dx_fracs", [-0.12, 0.0, 0.12])]
        dy_fracs = [float(x) for x in pcfg.get("dy_fracs", [-0.08, 0.0, 0.08])]
        align_rec_state = float(pcfg.get("align_recover_state", 0.70))
        align_rec_digit = float(pcfg.get("align_recover_digit", 0.65))
        align_rec_joint = float(pcfg.get("align_recover_joint", 0.50))
        conflict_margin = float(pcfg.get("digit_conflict_margin", 0.05))

        img = _bgr3(tight_crop)
        h, w = img.shape[:2]
        y0 = max(0, int(round(y0f * h)))
        y1 = min(h, int(round(y1f * h)))
        if y1 - y0 < 4 or w < 16:
            return {
                "digits": "?" * n,
                "all_valid": False,
                "resolved_all": False,
                "valid_count": 0,
                "mean_conf": 0.0,
                "min_conf": 0.0,
                "score": 0.0,
                "slots": [],
                "wheels": [self._empty_wheel(i, "tiny_crop") for i in range(n)],
                "grid": [x_starts[0], spans[0]],
                "variants_used": [],
                "accepted": False,
                "method": "mechanical_slots",
                "last_wheel_estimated": False,
                "carry_ok": False,
                "split": False,
                "used_cnn": False,
                "coarse_top": [],
            }

        use_cnn = bool(self.slot_cnn is not None and self.slot_cnn.available and mech.get("use_slot_cnn", True)) and not fixed_variants
        if not use_cnn:
            return self._read_mechanical_display_ocr(
                img,
                n=n,
                y0=y0,
                y1=y1,
                width_frac=width_frac,
                pad=pad,
                x_starts=x_starts,
                spans=spans,
                top_k=top_k,
                variants=variants,
                fixed_variants=fixed_variants,
                skip_conf=skip_conf,
                accept_mean=accept_mean,
                accept_min=accept_min,
                apply_ops_fn=apply_ops_fn,
            )
        assert self.slot_cnn is not None
        slot_h = float(y1 - y0)

        def crop_raw(x_start: float, span: float, i: int, dx_frac: float = 0.0, dy_frac: float = 0.0) -> np.ndarray | None:
            pitch = span / float(n)
            sw = pitch * width_frac
            cx = x_start + pitch * (i + 0.5)
            sx1 = (cx - sw / 2.0) * w + dx_frac * sw * w
            sx2 = (cx + sw / 2.0) * w + dx_frac * sw * w
            yy0 = y0 + dy_frac * slot_h
            yy1 = y1 + dy_frac * slot_h
            X1 = max(0, int(round(sx1)))
            X2 = min(w, int(round(sx2)))
            Y1 = max(0, int(round(yy0)))
            Y2 = min(h, int(round(yy1)))
            if X2 - X1 < 3 or Y2 - Y1 < 4:
                return None
            return np.ascontiguousarray(img[Y1:Y2, X1:X2])

        def crop_padded(x_start: float, span: float, i: int) -> np.ndarray | None:
            c = crop_raw(x_start, span, i)
            if c is None:
                return None
            if pad > 0:
                c = cv2.copyMakeBorder(c, 0, 0, pad, pad, cv2.BORDER_REPLICATE)
            return np.ascontiguousarray(c)

        # ---- stage 1: coarse grid search with the slot CNN -------------------
        grids = [(xs, sp) for sp in spans for xs in x_starts]
        flat: list[np.ndarray] = []
        layout: list[list[int | None]] = []
        for xs, sp in grids:
            row: list[int | None] = []
            for i in range(n):
                c = crop_raw(xs, sp, i)
                if c is None:
                    row.append(None)
                else:
                    row.append(len(flat))
                    flat.append(c)
            layout.append(row)
        preds = self.slot_cnn.classify_batch(flat)
        cnn_coarse: list[dict[str, Any]] = []
        for gi, (xs, sp) in enumerate(grids):
            qs: list[float] = []
            digits_c: list[str] = []
            for i in range(n):
                idx = layout[gi][i]
                if idx is None or idx >= len(preds):
                    qs.append(0.0)
                    digits_c.append("?")
                    continue
                p = preds[idx]
                q = max(float(p["aligned_digit_conf"]), 0.85 * float(p["transition_pair_conf"]))
                qs.append(q)
                if p["state"] == "aligned":
                    digits_c.append(str(p["digit"]))
                elif p["state"] == "transition":
                    digits_c.append(str(p["pair"]).lower() if str(p["pair"]).isdigit() else f"T{int(p['pair'])}")
                else:
                    digits_c.append("?" if p["state"] == "unreadable" else "U")
            qa = np.array(qs, dtype=np.float64)
            mean_q = float(qa.mean()) if qa.size else 0.0
            min_q = float(qa.min()) if qa.size else 0.0
            cnn_coarse.append(
                {
                    "x_start": xs,
                    "span": sp,
                    "score": mean_q + 0.5 * min_q,
                    "mean_conf": mean_q,
                    "min_conf": min_q,
                    "digits": "".join(digits_c),
                }
            )
        cnn_coarse.sort(key=lambda c: c["score"], reverse=True)
        cnn_top_k = max(1, min(len(grids), int(mech.get("cnn_top_k", 2))))
        coarse_report = [
            {"grid": [c["x_start"], c["span"]], "digits": c["digits"], "mean": round(c["mean_conf"], 4), "min": round(c["min_conf"], 4), "score": round(c["score"], 4)}
            for c in cnn_coarse[: max(cnn_top_k, 3)]
        ]

        # ---- stage 2: detailed per-slot aggregation ---------------------------
        def classify_probes(crops: list[np.ndarray | None]) -> list[dict[str, Any] | None]:
            idxs = [k for k, c in enumerate(crops) if c is not None]
            if not idxs:
                return [None] * len(crops)
            got = self.slot_cnn.classify_batch([crops[k] for k in idxs])  # type: ignore[union-attr,arg-type]
            out: list[dict[str, Any] | None] = [None] * len(crops)
            for pos, k in enumerate(idxs):
                out[k] = got[pos]
            return out

        def ocr_verifier(slot_padded: np.ndarray | None) -> tuple[bool, str, float]:
            if slot_padded is None:
                return False, "", 0.0
            text, conf = self.recognize_rec(slot_padded)
            digit, exact = _digit1(text)
            return bool(exact and text.strip()), digit if exact else "", float(conf)

        def apply_ocr_verifier(wheel: dict[str, Any], votes: list[tuple[str, float]]) -> None:
            valid = [(d, c) for d, c in votes if d]
            if not valid:
                wheel["ocr_digit"] = ""
                wheel["ocr_conf"] = 0.0
                wheel["ocr_verified"] = "none"
                return
            best_d, best_c = max(valid, key=lambda x: x[1])
            wheel["ocr_digit"] = best_d
            wheel["ocr_conf"] = round(best_c, 4)
            res = wheel.get("resolved")
            if res == "aligned":
                agree = any(d == wheel.get("digit") for d, _ in valid)
            elif res == "lower":
                agree = any(d == wheel.get("lower") or d == wheel.get("upper") for d, _ in valid)
            elif res == "estimated_zero":
                agree = any(d == "0" for d, _ in valid)
            else:
                wheel["ocr_verified"] = "none"
                return
            if agree:
                wheel["ocr_verified"] = "agree"
            else:
                wheel["ocr_verified"] = "disagree"
                if best_c >= ocr_veto_conf and res in ("aligned", "lower", "estimated_zero"):
                    wheel["conf"] = round(float(wheel.get("conf", 0.0)) * ocr_penalty, 4)

        def read_grid(x_start: float, span: float) -> dict[str, Any]:
            raw_crops = [crop_raw(x_start, span, i) for i in range(n)]
            raw_preds = classify_probes(raw_crops)
            used_variants: set[str] = set()
            wheels: list[dict[str, Any]] = []
            for i in range(n):
                rp = raw_preds[i]
                if rp is None:
                    wheels.append(self._empty_wheel(i, "no_crop"))
                    continue
                padded = crop_padded(x_start, span, i)
                ok_raw, d_raw, c_raw = ocr_verifier(padded)
                ocr_votes: list[tuple[str, float]] = [(d_raw, c_raw) if ok_raw else ("", 0.0)]

                raw_best_digit = int(np.argmax(rp["digit_probs"]))
                raw_aligned_conf = float(rp["state_probs"][0] * rp["digit_probs"][raw_best_digit])
                fast_aligned = bool(
                    rp["state_idx"] == 0
                    and rp["state_probs"][0] >= align_fast_state
                    and rp["digit_probs"][raw_best_digit] >= align_fast_digit
                    and raw_aligned_conf >= skip_conf
                )
                if fast_aligned:
                    wheel = {
                        "index": i,
                        "state": "aligned",
                        "digit": str(raw_best_digit),
                        "resolved": "aligned",
                        "conf": round(raw_aligned_conf, 4),
                        "state_conf": round(float(rp["state_probs"][0]), 4),
                        "digit_conf": round(float(rp["digit_probs"][raw_best_digit]), 4),
                        "pair_conf": 0.0,
                        "lower": None,
                        "upper": None,
                        "pair": None,
                        "carry_ok": None,
                        "last_wheel_estimated": False,
                        "split": False,
                        "realigned": None,
                        "reason": "fast_aligned",
                        "probes": 1,
                        "state_probs": [round(float(v), 4) for v in rp["state_probs"]],
                    }
                    apply_ocr_verifier(wheel, ocr_votes)
                    wheels.append(wheel)
                    continue

                # Build CNN probes: raw + enhancement variants (raw crop).
                probes: list[tuple[float, dict[str, Any]]] = [(1.0, rp)]
                probe_crops: list[np.ndarray | None] = []
                probe_ops: list[list[str]] = []
                for variant in variants:
                    ops = self._ops_from_variant(variant)
                    if not ops or raw_crops[i] is None:
                        continue
                    try:
                        proc = apply_ops_fn(raw_crops[i], ops)
                    except Exception:
                        continue
                    proc = _bgr3(proc)
                    probe_crops.append(proc)
                    probe_ops.append(ops)
                    used_variants.add(variant)
                if probe_crops:
                    vpreds = self.slot_cnn.classify_batch([c for c in probe_crops if c is not None])  # type: ignore[union-attr]
                    for ops, vp in zip(probe_ops, vpreds):
                        probes.append((1.0, vp))
                        if ocr_verify_variants and padded is not None:
                            try:
                                pcrop = apply_ops_fn(padded, ops)
                                ok_v, d_v, c_v = ocr_verifier(_bgr3(pcrop))
                                if ok_v:
                                    ocr_votes.append((d_v, c_v))
                            except Exception:
                                pass

                # Local (dx, dy) phase search for a misaligned but upright digit.
                phase_probes: list[tuple[float, float, float, dict[str, Any]]] = []
                if phase_enabled:
                    combos = [(dx, dy) for dx in dx_fracs for dy in dy_fracs if not (abs(dx) < 1e-9 and abs(dy) < 1e-9)]
                    p_crops = [crop_raw(x_start, span, i, dx, dy) for dx, dy in combos]
                    if p_crops:
                        ppreds = classify_probes(p_crops)
                        for (dx, dy), pp in zip(combos, ppreds):
                            if pp is None:
                                continue
                            pd = int(np.argmax(pp["digit_probs"]))
                            joint = float(pp["state_probs"][0] * pp["digit_probs"][pd])
                            phase_probes.append((dx, dy, joint, pp))

                def resolve_from_probe(pred: dict[str, Any], realigned: list[float] | None, reason: str) -> dict[str, Any]:
                    pd = int(np.argmax(pred["digit_probs"]))
                    joint = float(pred["state_probs"][0] * pred["digit_probs"][pd])
                    w = {
                        "index": i,
                        "state": "aligned",
                        "digit": str(pd),
                        "resolved": "aligned",
                        "conf": round(joint, 4),
                        "state_conf": round(float(pred["state_probs"][0]), 4),
                        "digit_conf": round(float(pred["digit_probs"][pd]), 4),
                        "pair_conf": 0.0,
                        "lower": None,
                        "upper": None,
                        "pair": None,
                        "carry_ok": None,
                        "last_wheel_estimated": False,
                        "split": False,
                        "realigned": realigned,
                        "reason": reason,
                        "probes": len(probes) + len(phase_probes),
                        "state_probs": [round(float(v), 4) for v in pred["state_probs"]],
                    }
                    apply_ocr_verifier(w, ocr_votes)
                    return w

                # Recovery candidates: phase probes with a confident aligned digit.
                rec = []
                for dx, dy, joint, pp in phase_probes:
                    pd = int(np.argmax(pp["digit_probs"]))
                    if (
                        pp["state_idx"] == 0
                        and pp["state_probs"][0] >= align_rec_state
                        and pp["digit_probs"][pd] >= align_rec_digit
                        and float(pp["state_probs"][0] * pp["digit_probs"][pd]) >= align_rec_joint
                    ):
                        rec.append((float(pp["state_probs"][0] * pp["digit_probs"][pd]), dx, dy, pp))
                if rec:
                    rec.sort(key=lambda r: r[0], reverse=True)
                    best_joint, bdx, bdy, bpred = rec[0]
                    bdigit = int(np.argmax(bpred["digit_probs"]))
                    conflict = any(
                        int(np.argmax(pp["digit_probs"])) != bdigit and joint2 >= best_joint - conflict_margin
                        for joint2, dx2, dy2, pp in rec[1:]
                    )
                    if not conflict:
                        wheels.append(resolve_from_probe(bpred, [round(bdx, 3), round(bdy, 3)], "phase_recovered"))
                        continue

                # Aggregate calibrated probabilities over raw + variants.
                agg = aggregate_probe_distributions(probes, tcfg)
                wheel = decide_wheel(i, agg, n, tcfg, probes=len(probes) + len(phase_probes))
                apply_ocr_verifier(wheel, ocr_votes)
                wheels.append(wheel)

            # Carry constraint for non-last transitioning wheels.
            if carry_check:
                apply_carry_constraint(wheels, n)

            acc = compute_display_acceptance(wheels, n, accept_mean, accept_min, tcfg)
            resolved_all = acc["resolved_all"]
            digits = acc["digits"]
            mean_conf = acc["mean_conf"]
            min_conf = acc["min_conf"]
            valid_count = acc["valid_count"]
            samples = acc["transition_slots"]
            any_split = acc["split"]
            last_est = acc["last_wheel_estimated"]
            all_carry_ok = acc["carry_ok"]
            accepted = acc["accepted"]
            score = acc["score"]
            return {
                "digits": digits,
                "all_valid": resolved_all,
                "resolved_all": resolved_all,
                "valid_count": int(valid_count),
                "mean_conf": round(mean_conf, 4),
                "min_conf": round(min_conf, 4),
                "score": round(score, 4),
                "wheels": [self._wheel_public(w) for w in wheels],
                "grid": [x_start, span],
                "variants_used": sorted(used_variants),
                "accepted": accepted,
                "method": "mechanical_slots",
                "last_wheel_estimated": last_est,
                "carry_ok": all_carry_ok,
                "split": any_split,
                "transition_slots": int(samples),
                "used_cnn": True,
            }

        grid_results = [read_grid(c["x_start"], c["span"]) for c in cnn_coarse[:cnn_top_k]]
        for g in grid_results:
            g["coarse_top"] = coarse_report
        grid_results.sort(
            key=lambda g: (
                bool(g.get("accepted")),
                bool(g.get("resolved_all")),
                int(g.get("valid_count", 0)),
                float(g.get("score", 0.0)),
            ),
            reverse=True,
        )
        return grid_results[0]
