"""Conservative OCR post-processing and field validation."""

from __future__ import annotations

import re
from typing import Any

# Common OCR digit confusions. Applied conservatively; substitutions reduce
# the effective confidence so a candidate full of letters cannot look certain.
_CONFUSION = {
    "O": "0", "o": "0", "Q": "0", "D": "0", "C": "0", "c": "0",
    "I": "1", "l": "1", "|": "1", "!": "1", "]": "1", "[": "1", "i": "1",
    "Z": "2", "z": "2", "S": "5", "s": "5", "B": "8",
    "G": "6", "b": "6", "g": "9", "q": "9", "T": "7", "A": "4", "j": "3",
}
_CONFUSION.update({str(i): str(i) for i in range(10)})

# Leading label fragments that occasionally leak into the serial crop:
# "No.", "No", "N.", "N", "Serial No.", "S/N", "SN", "Number".
_SERIAL_PREFIX_RE = re.compile(
    r"^\s*(?:serial\s*(?:no\.?|number|#)?|ser\.?\s*no\.?|s\s*/\s*n|sn|no\.?|n\s*[º°o]?\.?|number|#)\s*[:.\-]?\s*",
    re.IGNORECASE,
)
# "No." is sometimes read as "0." (or "0,") by the recogniser; printed serials
# carry no punctuation, so a leading 0 followed by a separator before digits
# is a label artifact, not a serial digit.
_OCR_LABEL_ARTIFACT_RE = re.compile(r"^\s*[0OoQDCc]\s*[.,]\s*(?=\d)")


def map_confusions(raw: str) -> tuple[str, int]:
    """Return digits-only string and the number of substituted characters."""
    raw = raw or ""
    subs = 0
    out = []
    for ch in raw:
        if ch.isdigit():
            out.append(ch)
        elif ch in _CONFUSION:
            out.append(_CONFUSION[ch])
            subs += 1
        # everything else (spaces, punctuation, non-mapped letters) is ignored
    return "".join(out), subs


def clean_serial(raw: str, min_digits: int = 8, max_digits: int = 16) -> dict[str, Any]:
    """Validate a serial-line OCR string. Returns text/valid/penalty.

    A leading label such as ``No.`` is stripped before digit mapping, otherwise
    its ``o`` would be converted to an extra leading zero.
    """
    original = (raw or "").strip()
    body = _SERIAL_PREFIX_RE.sub("", original, count=1)
    body = _OCR_LABEL_ARTIFACT_RE.sub("", body, count=1)
    # If the prefix regex swallowed everything (e.g. raw was just "No"), fall back.
    if not any(ch.isdigit() for ch in body) and any(ch.isdigit() for ch in original):
        body = original
    digits, subs = map_confusions(body)
    body_len = len(re.sub(r"\s+", "", body))
    # Count alphanumeric glyphs that were neither digits nor recognized confusions.
    foreign = sum(1 for ch in body if ch.isalnum() and not ch.isdigit() and ch not in _CONFUSION)
    if body_len == 0:
        return {"text": "", "valid": False, "digits": 0, "substitutions": 0, "foreign": 0, "penalty": 1.0}
    digit_ratio = len(digits) / max(1, len(digits) + foreign)
    valid = bool(
        min_digits <= len(digits) <= max_digits
        and digit_ratio >= 0.90
        and foreign <= 1
        and subs <= 2
    )
    penalty = max(0.35, 1.0 - 0.10 * subs - 0.08 * foreign)
    return {
        "text": digits,
        "valid": valid,
        "digits": len(digits),
        "substitutions": subs,
        "foreign": foreign,
        "digit_ratio": round(digit_ratio, 3),
        "penalty": round(penalty, 3),
    }


def format_reading(digits: str, decimal_places: int = 3) -> tuple[str, float | None]:
    """Format raw display digits as a decimal reading.

    The red (rightmost) wheels are the fractional part; default 3 decimals.
    Leading zeros are kept in the string form (``00041838`` -> ``00041.838``).
    """
    digits = "".join(ch for ch in (digits or "") if ch.isdigit())
    if not digits:
        return "", None
    dp = max(0, int(decimal_places))
    if dp == 0:
        return digits, float(int(digits))
    padded = digits.zfill(dp + 1)
    int_part, frac_part = padded[:-dp], padded[-dp:]
    value_str = f"{int_part}.{frac_part}"
    return value_str, float(value_str)


def clean_display(raw: str, decimal_places: int = 3, min_digits: int = 7, max_digits: int = 8) -> dict[str, Any]:
    """Validate a display OCR string (digits, optionally with a decimal mark).

    Mechanical gas-meter windows almost always carry 8 wheels (5 black integer
    + 3 red decimal), occasionally 7. Candidates outside min/max digits or with
    too many letter substitutions are marked invalid rather than reported as
    a confident reading.
    """
    text = (raw or "").strip()
    if not text:
        return {"digits": "", "value_str": "", "value": None, "valid": False, "substitutions": 0, "foreign": 0, "penalty": 1.0, "digit_ratio": 0.0}
    compact = re.sub(r"\s+", "", text)
    digits, subs = map_confusions(compact)
    foreign = sum(1 for ch in compact if ch.isalnum() and not ch.isdigit() and ch not in _CONFUSION)
    ratio = len(digits) / max(1, len(digits) + foreign)
    valid = bool(int(min_digits) <= len(digits) <= int(max_digits) and ratio >= 0.90 and subs <= 1 and foreign == 0)
    penalty = max(0.30, 1.0 - 0.15 * subs - 0.12 * foreign)
    value_str, value = format_reading(digits, decimal_places)
    return {
        "digits": digits,
        "value_str": value_str,
        "value": value,
        "valid": valid,
        "substitutions": subs,
        "foreign": foreign,
        "digit_ratio": round(ratio, 3),
        "penalty": round(penalty, 3),
    }
