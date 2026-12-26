"""Image I/O, EXIF handling and rotation helpers (BGR uint8 convention)."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def load_image(source: str | Path | bytes | np.ndarray) -> np.ndarray:
    """Load an image as BGR uint8, applying EXIF orientation first.

    PIL is used for decoding so non-ASCII paths, EXIF and bytes are handled the
    same way on desktop and in tests. ``cv2.imdecode``/``imread`` silently
    ignore some EXIF cases and non-ASCII filenames on Linux.
    """
    if isinstance(source, np.ndarray):
        if source.ndim != 3 or source.shape[2] != 3:
            raise ValueError(f"expected BGR HxWx3 image, got {source.shape}")
        return np.ascontiguousarray(source.astype(np.uint8, copy=False))
    if isinstance(source, (bytes, bytearray)):
        pil = Image.open(BytesIO(source))
    else:
        pil = Image.open(str(source))
    pil = ImageOps.exif_transpose(pil)
    if pil.mode != "RGB":
        pil = pil.convert("RGB")
    rgb = np.asarray(pil, dtype=np.uint8)
    return np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def rotate_correct(img: np.ndarray, k: int) -> np.ndarray:
    """Undo a clockwise rotation of ``k`` quarter-turns (k in 0..3).

    Training labels: class k means the stored image is upright-rotated
    clockwise by k*90 degrees. Correction therefore rotates counter-clockwise
    by k*90 degrees.
    """
    k = int(k) % 4
    if k == 0:
        return img
    if k == 1:
        return np.ascontiguousarray(cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE))
    if k == 2:
        return np.ascontiguousarray(cv2.rotate(img, cv2.ROTATE_180))
    return np.ascontiguousarray(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE))


def rotate_clockwise(img: np.ndarray, k: int) -> np.ndarray:
    """Rotate clockwise by k quarter-turns (used to build rotation tests)."""
    k = int(k) % 4
    if k == 0:
        return img
    if k == 1:
        return np.ascontiguousarray(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE))
    if k == 2:
        return np.ascontiguousarray(cv2.rotate(img, cv2.ROTATE_180))
    return np.ascontiguousarray(cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE))
