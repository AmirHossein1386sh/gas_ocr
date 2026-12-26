"""Portable OpenCV preprocessing operations.

Ops are written as compact strings in config, e.g. ``"gamma:0.55"``,
``"clahe:2.0"``, ``"bilateral:5"``, ``"unsharp:1.2:1.5"``. Every operation
is deliberately simple so it maps 1:1 to mobile C++/OpenCV code.
"""

from __future__ import annotations

import cv2
import numpy as np


def _gamma(img: np.ndarray, gamma: float) -> np.ndarray:
    # Standard gamma curve: gamma < 1 brightens (lifts shadows), gamma > 1
    # darkens highlights. Config uses gamma:0.55 for dark images and
    # gamma:1.55 for bright ones.
    g = max(1e-3, float(gamma))
    table = np.array([((i / 255.0) ** g) * 255.0 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, table)


def _clahe(img: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    if img.ndim == 2:
        return cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(grid, grid)).apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def _bilateral(img: np.ndarray, d: float = 5.0) -> np.ndarray:
    d = int(round(d))
    if d % 2 == 0:
        d += 1
    d = max(3, d)
    return cv2.bilateralFilter(img, d=d, sigmaColor=35, sigmaSpace=35)


def _unsharp(img: np.ndarray, amount: float = 1.2, sigma: float = 1.5) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), float(sigma))
    return cv2.addWeighted(img, 1.0 + float(amount), blur, -float(amount), 0)


def _grayscale(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def apply_ops(img: np.ndarray, ops: list[str]) -> np.ndarray:
    out = img
    for op in ops:
        name, *args = str(op).split(":")
        vals = [float(a) for a in args]
        if name == "gamma":
            out = _gamma(out, vals[0])
        elif name == "clahe":
            out = _clahe(out, vals[0] if vals else 2.0)
        elif name == "bilateral":
            out = _bilateral(out, vals[0] if vals else 5.0)
        elif name == "unsharp":
            out = _unsharp(out, vals[0] if vals else 1.2, vals[1] if len(vals) > 1 else 1.5)
        elif name == "grayscale":
            out = _grayscale(out)
        elif name == "none":
            continue
        else:
            raise ValueError(f"unknown preprocessing op: {op}")
    return out


def upscale_to_min_side(img: np.ndarray, min_side: int, max_factor: float = 3.0) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    short = min(h, w)
    if short <= 0 or short >= min_side:
        return img, 1.0
    factor = min(float(max_factor), float(min_side) / float(short))
    if factor <= 1.01:
        return img, 1.0
    interp = cv2.INTER_CUBIC if img.ndim == 3 else cv2.INTER_CUBIC
    out = cv2.resize(img, (max(1, round(w * factor)), max(1, round(h * factor))), interpolation=interp)
    return out, factor


def flag_ops(flags: list[str], mapping: dict[str, list[str]], limit: int = 2) -> list[tuple[str, list[str]]]:
    """Return ``(flag, ops)`` for the most relevant quality flags.

    Hard exposure issues are ordered first; at most ``limit`` groups are used
    so filters never stack into an over-processed image.
    """
    order = ["dark", "bright", "low_contrast", "noisy", "blurry", "glare"]
    out: list[tuple[str, list[str]]] = []
    for flag in order:
        if flag in flags and flag in mapping:
            out.append((flag, list(mapping[flag])))
            if len(out) >= limit:
                break
    return out


def rescue_ops(quality: dict, cfg: dict) -> tuple[str, list[str]] | None:
    """Single detector-rescue variant for a severe exposure/contrast issue."""
    groups = flag_ops(quality.get("flags", []), cfg.get("preprocess", {}).get("rescue_ops", {}), limit=1)
    if not groups:
        return None
    flag, ops = groups[0]
    # Blur alone is not a safe reason to filter before detection.
    if flag == "blurry":
        return None
    return flag, ops


def crop_variant_ops(quality: dict, cfg: dict, kind: str) -> list[tuple[str, list[str]]]:
    """Ordered crop-enhancement variants (raw is implicit and always first)."""
    mapping = cfg.get("preprocess", {}).get("crop_ops", {})
    groups = flag_ops(quality.get("flags", []), mapping, limit=2)
    if not groups:
        # Still offer one generic rescue variant for weak OCR on clean-looking crops.
        groups = [("generic", ["clahe:1.8"])]
    if kind == "serial":
        groups.append(("gray_clahe", ["grayscale", "clahe:2.0"]))
    return groups
