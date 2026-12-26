"""Mechanical odometer display resolution logic (slot-CNN v2).

Pure, model-free helpers used by ``PaddleOcrOnnx.read_mechanical_display``.
Keeping the probability aggregation, lower-digit transition rule, carry
constraint, last-wheel rule and acceptance gates here makes them directly
testable without loading ONNX models.

Rules (see docs/ENGINE.md):
  * aggregation averages calibrated state/digit/pair probabilities across
    raw + enhancement probes; aligned/transition split votes => uncertain;
  * a transition ``d -> (d+1)%10`` publishes the lower digit ``d`` only when
    ``state_conf >= trans_state_min`` and ``pair_conf >= pair_min``;
  * for a non-last transitioning wheel the right-hand wheels must be near
    9s (before carry) or 0s (after carry), otherwise the transition is not
    confirmed (``carry_ok=False``);
  * an unreadable last wheel resolves to ``0`` with
    ``last_wheel_estimated=True``; an unreadable wheel in slots 0..n-2 never
    resolves, so 7-digit slot readings cannot be accepted;
  * a display is accepted only when all slots resolve, no slot is split, all
    pair/carry gates pass, and mean/min confidence gates pass.
"""

from __future__ import annotations

from typing import Any

import numpy as np

RESOLVED_KINDS = ("aligned", "lower", "estimated_zero")


def aggregate_probe_distributions(probes: list[tuple[float, dict[str, Any]]], cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Average calibrated state/digit/pair probabilities across probes.

    ``probes`` is a list of ``(weight, pred)`` where ``pred`` is a
    ``SlotDigitCnn.classify_batch`` entry.  Digit probabilities are averaged
    conditioned on aligned state and pair probabilities conditioned on
    transition state, so an aligned probe cannot dilute the pair posterior
    and vice versa.
    """
    cfg = cfg or {}
    split_share = float(cfg.get("split_share_min", 0.25))
    split_probe_conf = float(cfg.get("split_probe_conf", 0.65))
    split_vote_share = float(cfg.get("split_vote_share_min", 0.20))
    total_w = float(sum(max(0.0, float(wt)) for wt, _ in probes))
    if total_w <= 1e-12:
        return {
            "state_probs": [0.0, 0.0, 1.0],
            "digit_probs": [0.1] * 10,
            "pair_probs": [0.1] * 10,
            "p_align": 0.0,
            "p_trans": 0.0,
            "p_unread": 1.0,
            "split": False,
            "a_votes": 0.0,
            "t_votes": 0.0,
            "total_w": 0.0,
        }
    st = np.zeros(3, dtype=np.float64)
    all_dp = np.zeros(10, dtype=np.float64)
    all_pp = np.zeros(10, dtype=np.float64)
    aw = 0.0
    tw = 0.0
    a_votes = 0.0
    t_votes = 0.0
    for wt, pr in probes:
        wt = max(0.0, float(wt))
        sp = np.asarray(pr["state_probs"], dtype=np.float64)
        st += wt * sp
        aw += wt * float(sp[0])
        tw += wt * float(sp[1])
        all_dp += wt * float(sp[0]) * np.asarray(pr["digit_probs"], dtype=np.float64)
        all_pp += wt * float(sp[1]) * np.asarray(pr["pair_probs"], dtype=np.float64)
        if int(pr.get("state_idx", int(np.argmax(sp)))) == 0 and float(pr.get("state_conf", float(sp.max()))) >= split_probe_conf:
            a_votes += wt
        if int(pr.get("state_idx", int(np.argmax(sp)))) == 1 and float(pr.get("state_conf", float(sp.max()))) >= split_probe_conf:
            t_votes += wt
    st /= total_w
    dprobs = all_dp / aw if aw > 1e-12 else np.full(10, 0.1)
    pprobs = all_pp / tw if tw > 1e-12 else np.full(10, 0.1)
    dprobs = dprobs / max(1e-12, float(dprobs.sum()))
    pprobs = pprobs / max(1e-12, float(pprobs.sum()))
    p_align, p_trans, p_unread = float(st[0]), float(st[1]), float(st[2])
    split = bool(
        (p_align >= split_share and p_trans >= split_share)
        or (a_votes > 0 and t_votes > 0 and min(a_votes, t_votes) / max(1e-12, total_w) >= split_vote_share)
    )
    return {
        "state_probs": [p_align, p_trans, p_unread],
        "digit_probs": [float(v) for v in dprobs],
        "pair_probs": [float(v) for v in pprobs],
        "p_align": p_align,
        "p_trans": p_trans,
        "p_unread": p_unread,
        "split": split,
        "a_votes": a_votes,
        "t_votes": t_votes,
        "total_w": total_w,
    }


def empty_wheel(i: int, reason: str = "no_crop") -> dict[str, Any]:
    return {
        "index": int(i),
        "state": "unreadable",
        "digit": "",
        "resolved": "unresolved",
        "conf": 0.0,
        "state_conf": 0.0,
        "digit_conf": 0.0,
        "pair_conf": 0.0,
        "lower": None,
        "upper": None,
        "pair": None,
        "carry_ok": None,
        "last_wheel_estimated": False,
        "split": False,
        "realigned": None,
        "reason": reason,
        "ocr_digit": "",
        "ocr_conf": 0.0,
        "ocr_verified": "none",
        "probes": 0,
        "state_probs": [0.0, 0.0, 1.0],
    }


def decide_wheel(
    index: int,
    agg: dict[str, Any],
    n_slots: int,
    cfg: dict[str, Any] | None = None,
    probes: int = 0,
) -> dict[str, Any]:
    """Turn an aggregated distribution into a wheel decision (pre-carry)."""
    cfg = cfg or {}
    align_state_min = float(cfg.get("align_state_min", 0.55))
    align_digit_min = float(cfg.get("align_digit_min", 0.40))
    trans_state_min = float(cfg.get("trans_state_min", 0.55))
    pair_min = float(cfg.get("pair_min", 0.60))
    unreadable_state_min = float(cfg.get("unreadable_state_min", 0.55))
    last_unreadable_as_zero = bool(cfg.get("last_unreadable_as_zero", True))
    p_align = float(agg["p_align"])
    p_trans = float(agg["p_trans"])
    p_unread = float(agg["p_unread"])
    split = bool(agg.get("split", False))
    wheel: dict[str, Any] = {
        "index": int(index),
        "state": "uncertain",
        "digit": "",
        "resolved": "unresolved",
        "conf": 0.0,
        "state_conf": 0.0,
        "digit_conf": 0.0,
        "pair_conf": 0.0,
        "lower": None,
        "upper": None,
        "pair": None,
        "carry_ok": None,
        "last_wheel_estimated": False,
        "split": split,
        "realigned": None,
        "reason": "split" if split else "uncertain",
        "probes": int(probes),
        "state_probs": [round(float(v), 4) for v in agg["state_probs"]],
    }
    if split:
        return wheel
    if p_align >= align_state_min and p_align >= p_trans and p_align >= p_unread:
        dprobs = np.asarray(agg["digit_probs"], dtype=np.float64)
        digit = int(np.argmax(dprobs))
        digit_conf = float(dprobs[digit])
        wheel.update({"state": "aligned", "state_conf": round(p_align, 4), "digit_conf": round(digit_conf, 4)})
        if digit_conf >= align_digit_min:
            wheel.update(
                {
                    "digit": str(digit),
                    "resolved": "aligned",
                    "conf": round(p_align * digit_conf, 4),
                    "reason": "avg_aligned",
                }
            )
        else:
            wheel["reason"] = "digit_low"
    elif p_trans >= trans_state_min and p_trans >= p_align and p_trans >= p_unread:
        pprobs = np.asarray(agg["pair_probs"], dtype=np.float64)
        lower = int(np.argmax(pprobs))
        pair_conf = float(pprobs[lower])
        wheel.update(
            {
                "state": "transition",
                "state_conf": round(p_trans, 4),
                "pair_conf": round(pair_conf, 4),
                "lower": lower,
                "upper": (lower + 1) % 10,
                "pair": f"{lower}->{(lower + 1) % 10}",
            }
        )
        if pair_conf >= pair_min:
            wheel.update(
                {
                    "digit": str(lower),
                    "resolved": "lower",
                    "conf": round(p_trans * pair_conf, 4),
                    "reason": "transition_lower",
                }
            )
        else:
            wheel["reason"] = "pair_low"
    elif p_unread >= unreadable_state_min and p_unread >= p_align and p_unread >= p_trans:
        wheel.update({"state": "unreadable", "state_conf": round(p_unread, 4), "reason": "unreadable"})
        if index == n_slots - 1 and last_unreadable_as_zero:
            wheel.update(
                {
                    "digit": "0",
                    "resolved": "estimated_zero",
                    "conf": round(p_unread, 4),
                    "last_wheel_estimated": True,
                    "reason": "last_wheel_unreadable_zero",
                }
            )
    else:
        wheel["reason"] = "state_low"
    return wheel


def apply_carry_constraint(wheels: list[dict[str, Any]], n_slots: int | None = None) -> bool:
    """Veto lower-digit transitions whose right-hand wheels cannot follow.

    If black wheel ``i`` is a transition ``d -> d+1``, every right-hand wheel
    is either still near its 9 end (before carry) or has just wrapped to 0
    (after carry).  Any other combination (e.g. ``...d|4...``) rejects the
    transition.  Returns True when no transition failed the constraint.
    """
    n = len(wheels) if n_slots is None else int(n_slots)
    all_ok = True
    for i in range(max(0, n - 1)):
        w_i = wheels[i]
        if w_i.get("resolved") != "lower":
            continue
        old_all_9 = True
        new_all_0 = True
        for j in range(i + 1, n):
            wj = wheels[j]
            rj = wj.get("resolved")
            if rj == "aligned":
                old = new = int(wj["digit"])
            elif rj == "lower":
                old = int(wj["lower"])
                new = int(wj["upper"])
            elif rj == "estimated_zero":
                old = new = 0
            else:
                old = new = -1
            old_all_9 = bool(old_all_9 and old == 9)
            new_all_0 = bool(new_all_0 and new == 0)
        ok = bool(old_all_9 or new_all_0)
        w_i["carry_ok"] = ok
        if not ok:
            all_ok = False
            w_i.update({"resolved": "unresolved", "digit": "", "conf": 0.0, "reason": "carry_mismatch"})
    return all_ok


def compute_display_acceptance(
    wheels: list[dict[str, Any]],
    n_slots: int,
    accept_mean: float,
    accept_min: float,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute final display digits and acceptance from resolved wheels."""
    cfg = cfg or {}
    pair_min = float(cfg.get("pair_min", 0.60))
    trans_state_min = float(cfg.get("trans_state_min", 0.55))
    resolved_all = all(w.get("resolved") in RESOLVED_KINDS for w in wheels)
    digits = "".join(str(w.get("digit")) if w.get("resolved") in RESOLVED_KINDS else "?" for w in wheels)
    confs = np.array([float(w.get("conf", 0.0)) for w in wheels], dtype=np.float64)
    mean_conf = float(confs.mean()) if confs.size else 0.0
    min_conf = float(confs.min()) if confs.size else 0.0
    valid_count = sum(1 for w in wheels if w.get("resolved") in RESOLVED_KINDS)
    transition_slots = sum(1 for w in wheels if w.get("resolved") == "lower")
    pair_ok = all(
        (w.get("resolved") != "lower")
        or (float(w.get("pair_conf", 0.0)) >= pair_min and float(w.get("state_conf", 0.0)) >= trans_state_min)
        for w in wheels
    )
    any_split = any(bool(w.get("split")) for w in wheels)
    last_est = bool(n_slots > 0 and wheels and wheels[n_slots - 1].get("last_wheel_estimated"))
    last_resolved = bool(n_slots > 0 and len(wheels) == n_slots and wheels[n_slots - 1].get("resolved") in RESOLVED_KINDS)
    all_carry_ok = all(w.get("carry_ok") is not False for w in wheels)
    accepted = bool(
        resolved_all
        and len(wheels) == n_slots
        and last_resolved
        and len(digits) == n_slots
        and digits.isdigit()
        and not any_split
        and pair_ok
        and all_carry_ok
        and mean_conf >= accept_mean
        and min_conf >= accept_min
    )
    return {
        "digits": digits,
        "resolved_all": resolved_all,
        "valid_count": int(valid_count),
        "mean_conf": round(mean_conf, 4),
        "min_conf": round(min_conf, 4),
        "score": round(mean_conf + 0.5 * min_conf, 4),
        "accepted": accepted,
        "last_wheel_estimated": last_est,
        "carry_ok": all_carry_ok,
        "split": any_split,
        "transition_slots": int(transition_slots),
        "pair_ok": bool(pair_ok),
    }
