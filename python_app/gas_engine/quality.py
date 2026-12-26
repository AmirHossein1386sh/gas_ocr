"""OpenCV quality analysis: exposure, contrast, blur, noise, glare."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _round(d: dict[str, float]) -> dict[str, float]:
    return {k: round(float(v), 5) for k, v in d.items()}


def analyze_quality(img: np.ndarray, thresholds: dict[str, Any], analyse_side: int = 640) -> dict[str, Any]:
    """Compute brightness, contrast, blur, noise and glare metrics.

    Works on a downscaled copy for speed (important on mobile). The image is
    expected to be upright; metrics are mostly rotation invariant.
    """
    h, w = img.shape[:2]
    if max(h, w) > analyse_side:
        scale = analyse_side / float(max(h, w))
        small = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = img
    if small.ndim == 2:
        small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    l = lab[:, :, 0].astype(np.float32) / 255.0
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.float32) / 255.0
    v = hsv[:, :, 2].astype(np.float32) / 255.0

    mean = float(l.mean())
    median = float(np.median(l))
    std = float(l.std())
    p5, p95, p98 = (float(x) for x in np.percentile(l, [5, 95, 98]))

    gray_u8 = (l * 255.0).astype(np.uint8)
    lap_var = float(cv2.Laplacian(gray_u8, cv2.CV_32F, ksize=3).var())
    gx = cv2.Sobel(l, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy) * 1000.0)

    # Robust noise estimate: MAD of the high-pass residual on luminance.
    residual = l - cv2.GaussianBlur(l, (0, 0), 1.2)
    noise_sigma = float(1.4826 * np.median(np.abs(residual - np.median(residual))))

    glare_mask = (v >= 0.97) & (s <= 0.12)
    glare_frac = float(glare_mask.mean())
    dark_frac = float((l <= 0.06).mean())
    bright_frac = float((l >= 0.97).mean())
    saturated_frac = float((l >= 0.98).mean())

    q = thresholds
    flags: list[str] = []
    if mean < q.get("dark_mean_max", 0.30) or median < q.get("dark_median_max", 0.28):
        flags.append("dark")
    if mean > q.get("bright_mean_min", 0.76) or (p98 >= q.get("bright_p98_min", 0.985) and saturated_frac >= q.get("bright_sat_frac_min", 0.45)):
        flags.append("bright")
    if std < q.get("low_contrast_std_min", 0.115):
        flags.append("low_contrast")
    if lap_var < q.get("blur_lap_var_min", 55.0):
        flags.append("blurry")
    if noise_sigma > q.get("noisy_sigma_max", 0.060):
        flags.append("noisy")
    if glare_frac > q.get("glare_frac_max", 0.020):
        flags.append("glare")
    if min(h, w) < q.get("low_res_short_min", 420):
        flags.append("low_res")

    hard = {"dark", "bright", "glare", "low_res"}
    if not flags:
        overall = "good"
    elif any(f in hard for f in flags):
        overall = "poor"
    else:
        overall = "fair"

    heavy = {"dark", "bright", "glare", "low_res", "blurry", "noisy"}
    severity = sum(1 for f in flags if f in heavy)
    return {
        "overall": overall,
        "flags": flags,
        "severity": severity,
        "metrics": _round(
            {
                "width": w,
                "height": h,
                "luma_mean": mean,
                "luma_median": median,
                "luma_std": std,
                "p5": p5,
                "p95": p95,
                "p98": p98,
                "lap_var": lap_var,
                "tenengrad": tenengrad,
                "noise_sigma": noise_sigma,
                "glare_frac": glare_frac,
                "dark_frac": dark_frac,
                "bright_frac": bright_frac,
                "saturated_frac": saturated_frac,
            }
        ),
    }


def quality_flag_ok(quality: dict[str, Any], flag: str) -> bool:
    return flag in quality.get("flags", [])
