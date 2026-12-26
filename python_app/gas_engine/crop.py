"""Padded crops around detector boxes, with coordinates kept for debugging."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CropResult:
    kind: str
    image: np.ndarray
    box_xyxy: tuple[int, int, int, int]  # clipped pixel box in the source image
    det_box_xyxy: tuple[float, float, float, float]
    pad_x: float
    pad_y: float


def padded_crop(img: np.ndarray, box: tuple[float, float, float, float], pad_x_frac: float, pad_y_frac: float, kind: str = "") -> CropResult:
    """Crop ``box`` from ``img`` with padding proportional to the box size.

    Padding is clipped to image bounds; the minimum crop is 2x2 pixels.
    """
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    px, py = pad_x_frac * bw, pad_y_frac * bh
    X1 = max(0, int(round(x1 - px)))
    Y1 = max(0, int(round(y1 - py)))
    X2 = min(w, int(round(x2 + px)))
    Y2 = min(h, int(round(y2 + py)))
    if X2 - X1 < 2:
        X2 = min(w, X1 + 2)
    if Y2 - Y1 < 2:
        Y2 = min(h, Y1 + 2)
    crop = np.ascontiguousarray(img[Y1:Y2, X1:X2])
    return CropResult(kind=kind, image=crop, box_xyxy=(X1, Y1, X2, Y2), det_box_xyxy=(x1, y1, x2, y2), pad_x=float(px), pad_y=float(py))
