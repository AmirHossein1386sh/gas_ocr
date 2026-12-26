"""Unit and integration tests for the standalone gas-meter OCR engine.

Run with the engine venv:
    .venv/bin/python -m unittest discover -s tests -v

Golden vectors live in tests/golden.json (regenerate after deliberate model
or config changes with `.venv/bin/python scripts/make_golden.py`).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gas_engine.crop import padded_crop  # noqa: E402
from gas_engine.detector import Detection, OnnxDetector, nms_indices  # noqa: E402
from gas_engine.image_io import load_image, rotate_clockwise, rotate_correct  # noqa: E402
from gas_engine.mechanical import (  # noqa: E402
    aggregate_probe_distributions,
    apply_carry_constraint,
    compute_display_acceptance,
    decide_wheel,
)
from gas_engine.ocr import _digit1  # noqa: E402
from gas_engine.orientation import OrientationClassifier, softmax, tta_average  # noqa: E402
from gas_engine.postprocess import clean_display, clean_serial, format_reading, map_confusions  # noqa: E402
from gas_engine.preprocess import apply_ops, upscale_to_min_side  # noqa: E402
from gas_engine.quality import analyze_quality  # noqa: E402

GOLDEN_PATH = ROOT / "tests" / "golden.json"


def load_golden() -> dict:
    if not GOLDEN_PATH.exists():
        raise unittest.SkipTest(f"golden file missing: {GOLDEN_PATH}; run scripts/make_golden.py")
    return json.loads(GOLDEN_PATH.read_text())


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class TestPostprocess(unittest.TestCase):
    def test_map_confusions(self) -> None:
        self.assertEqual(map_confusions("O1I2S8"), ("011258", 3))
        self.assertEqual(map_confusions("123"), ("123", 0))

    def test_clean_serial(self) -> None:
        r = clean_serial("No20240404195529")
        self.assertEqual(r["text"], "20240404195529")
        self.assertTrue(r["valid"])
        r = clean_serial("Serial No. 003604338425483")
        self.assertEqual(r["text"], "003604338425483")
        self.assertTrue(r["valid"])
        r = clean_serial("S/N: 0815 1111")
        self.assertEqual(r["text"], "08151111")
        self.assertTrue(r["valid"])
        # Short / letter-heavy strings must not be valid serials.
        self.assertFalse(clean_serial("ABC")["valid"])
        self.assertFalse(clean_serial("1234567")["valid"])
        self.assertFalse(clean_serial("2026ABCD1234")["valid"])
        # Pure label without digits stays empty and invalid.
        r = clean_serial("No.")
        self.assertEqual(r["text"], "")
        self.assertFalse(r["valid"])
        # OCR reading of the "No." prefix as "0." must not add a leading digit.
        r = clean_serial("0.20240204108856")
        self.assertEqual(r["text"], "20240204108856")
        self.assertTrue(r["valid"])
        r = clean_serial("o.20240204108856")
        self.assertEqual(r["text"], "20240204108856")
        self.assertTrue(r["valid"])
        r = clean_serial("020240204108856")
        self.assertEqual(r["text"], "020240204108856")  # genuine leading zero kept

    def test_clean_display(self) -> None:
        r = clean_display("00041838")
        self.assertEqual(r["digits"], "00041838")
        self.assertEqual(r["value_str"], "00041.838")
        self.assertAlmostEqual(r["value"], 41.838, places=6)
        self.assertTrue(r["valid"])
        r = clean_display("08151.111")
        self.assertEqual(r["digits"], "08151111")
        self.assertEqual(r["value_str"], "08151.111")
        self.assertTrue(r["valid"])
        self.assertEqual(clean_display("0041838")["value_str"], "0041.838")
        # Garbage / wrong length must be invalid.
        self.assertFalse(clean_display("G4Slt83=1403")["valid"])
        self.assertFalse(clean_display("1234")["valid"])
        self.assertEqual(format_reading("", 3), ("", None))

    def test_display_value_is_str_with_leading_zeros(self) -> None:
        r = clean_display("00909065", decimal_places=3)
        self.assertEqual(r["value_str"], "00909.065")
        self.assertAlmostEqual(r["value"], 909.065, places=6)


class TestPreprocessQualityCrop(unittest.TestCase):
    def test_ops(self) -> None:
        img = np.full((40, 30, 3), 80, dtype=np.uint8)
        bright = apply_ops(img, ["gamma:0.55"])
        self.assertEqual(bright.shape, img.shape)
        self.assertGreater(float(bright.mean()), float(img.mean()))
        dark = apply_ops(img, ["gamma:1.6"])
        self.assertLess(float(dark.mean()), float(img.mean()))
        self.assertEqual(apply_ops(img, ["clahe:2.0"]).shape, img.shape)
        self.assertEqual(apply_ops(img, ["bilateral:5"]).shape, img.shape)
        self.assertEqual(apply_ops(img, ["unsharp:1.2:1.5"]).shape, img.shape)
        gray = apply_ops(img, ["grayscale", "clahe:2.0"])
        self.assertEqual(gray.ndim, 2)
        with self.assertRaises(ValueError):
            apply_ops(img, ["does_not_exist"])

    def test_upscale(self) -> None:
        img = np.zeros((30, 40, 3), dtype=np.uint8)
        out, factor = upscale_to_min_side(img, 72, 3.0)
        self.assertAlmostEqual(factor, 72 / 30, places=5)
        self.assertEqual(out.shape[:2], (72, 96))
        out2, factor2 = upscale_to_min_side(img, 20, 3.0)
        self.assertEqual(factor2, 1.0)
        self.assertIs(out2, img)

    def test_padded_crop_geometry(self) -> None:
        img = np.arange(100 * 200 * 3, dtype=np.uint8).reshape(100, 200, 3)
        c = padded_crop(img, (50.0, 40.0, 100.0, 80.0), 0.12, 0.30)
        # bw=50 -> pad 6 px; bh=40 -> pad 12 px
        self.assertEqual(c.box_xyxy, (44, 28, 106, 92))
        self.assertEqual(c.image.shape, (64, 62, 3))
        # Clamping to image bounds.
        c2 = padded_crop(img, (0.0, 0.0, 10.0, 10.0), 0.5, 0.5)
        self.assertEqual(c2.box_xyxy[0], 0)
        self.assertEqual(c2.box_xyxy[1], 0)
        self.assertEqual(c2.box_xyxy[2], 15)
        self.assertEqual(c2.box_xyxy[3], 15)

    def test_quality_flags(self) -> None:
        th = {
            "dark_mean_max": 0.30,
            "dark_median_max": 0.28,
            "bright_mean_min": 0.76,
            "bright_p98_min": 0.985,
            "bright_sat_frac_min": 0.45,
            "low_contrast_std_min": 0.115,
            "noisy_sigma_max": 0.060,
            "glare_frac_max": 0.020,
            "blur_lap_var_min": 55.0,
            "low_res_short_min": 420,
        }
        dark = np.full((500, 500, 3), 12, dtype=np.uint8)
        q = analyze_quality(dark, th)
        self.assertIn("dark", q["flags"])
        self.assertEqual(q["overall"], "poor")
        bright = np.full((500, 500, 3), 248, dtype=np.uint8)
        q = analyze_quality(bright, th)
        self.assertIn("bright", q["flags"])
        lowres = np.full((200, 300, 3), 128, dtype=np.uint8)
        q = analyze_quality(lowres, th)
        self.assertIn("low_res", q["flags"])
        self.assertIn("low_contrast", q["flags"])


class TestDetector(unittest.TestCase):
    def test_nms_indices(self) -> None:
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        self.assertEqual(nms_indices(boxes, scores, 0.5), [0, 2])
        self.assertEqual(nms_indices(np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), 0.5), [])

    def test_decode_synthetic(self) -> None:
        det = OnnxDetector.__new__(OnnxDetector)
        det.conf_threshold = 0.25
        det.iou_threshold = 0.7
        raw = np.zeros((1, 6, 18900), dtype=np.float32)
        # display box: center (100,100), w=20, h=10, score .9
        raw[0, :, 5] = [100, 100, 20, 10, 0.9, 0.1]
        # serial box: center (200,50), w=40, h=8, score .8
        raw[0, :, 7] = [200, 50, 40, 8, 0.2, 0.8]
        # low-score box ignored
        raw[0, :, 9] = [10, 10, 5, 5, 0.1, 0.1]
        geo = {"scale": 1.0, "pad_x": 0.0, "pad_y": 0.0, "orig_w": 500.0, "orig_h": 500.0}
        dets = det.decode(raw, geo)
        by = {d.name: d for d in dets}
        self.assertEqual(set(by), {"display", "serial"})
        self.assertAlmostEqual(by["display"].conf, 0.9, places=5)
        self.assertEqual(tuple(round(v, 3) for v in by["display"].xyxy), (90.0, 95.0, 110.0, 105.0))
        self.assertAlmostEqual(by["serial"].conf, 0.8, places=5)
        self.assertEqual(tuple(round(v, 3) for v in by["serial"].xyxy), (180.0, 46.0, 220.0, 54.0))

    def test_preprocess_shape_and_range(self) -> None:
        det = OnnxDetector.__new__(OnnxDetector)
        det.imgsz = 320
        img = np.zeros((200, 400, 3), dtype=np.uint8)
        x = det.preprocess(img)
        self.assertEqual(x.shape, (1, 3, 320, 320))
        self.assertEqual(x.dtype, np.float32)
        self.assertGreaterEqual(float(x.min()), 0.0)
        self.assertLessEqual(float(x.max()), 1.0)
        # padded top/bottom rows are gray 114 -> 114/255
        self.assertAlmostEqual(float(x[0, 0, 0, 0]), 114 / 255.0, places=4)

    def test_detector_golden(self) -> None:
        g = load_golden()
        det = OnnxDetector(ROOT / "assets" / "engine" / "v1" / "detector_v3_960.onnx", imgsz=960)
        for case in g["detector"]:
            img = load_image(ROOT / case["image"])
            img = rotate_correct(img, int(case["orientation_k"]))
            dets = {d.name: d for d in det.detect(img)}
            self.assertEqual(set(dets), set(case["detections"]), case["image"])
            for name, exp in case["detections"].items():
                got = dets[name]
                self.assertGreaterEqual(box_iou(got.xyxy, exp["xyxy"]), 0.999, f"{case['image']} {name}")
                self.assertLess(abs(got.conf - exp["conf"]), 2e-3, f"{case['image']} {name}")


class TestOrientation(unittest.TestCase):
    def test_softmax(self) -> None:
        p = softmax(np.array([1.0, 2.0, 3.0, 4.0]))
        self.assertAlmostEqual(float(p.sum()), 1.0, places=9)
        self.assertTrue(np.all(p > 0))

    def test_rotate_roundtrip(self) -> None:
        img = np.zeros((20, 30, 3), dtype=np.uint8)
        img[0:3, 0:5] = (0, 0, 255)
        img[10:12, 20:25] = (0, 255, 0)
        for k in (1, 2, 3):
            rot = rotate_clockwise(img, k)
            self.assertFalse(np.array_equal(rot, img))
            back = rotate_correct(rot, k)
            self.assertTrue(np.array_equal(back, img), f"k={k}")

    def test_classifier_golden(self) -> None:
        g = load_golden()
        clf = OrientationClassifier(ROOT / "assets" / "engine" / "v1" / "orientation_4class.onnx", imgsz=256)
        self.assertTrue(clf.available)
        for case in g["orientation"]:
            info = clf.classify(load_image(ROOT / case["image"]))
            self.assertEqual(info["k"], int(case["k"]), case["image"])
            self.assertAlmostEqual(info["confidence"], float(case["confidence"]), delta=2e-4, msg=case["image"])
            self.assertAlmostEqual(float(info.get("margin", 0.0)), float(case.get("margin", 0.0)), delta=2e-4, msg=case["image"])
            self.assertAlmostEqual(float(sum(info["probs"])), 1.0, places=4)

    def test_tta_equivariance_exact(self) -> None:
        # A stored image that is clockwise-rotated by k_true produces, after
        # rotating the input clockwise by j, a clean peak at (k_true + j) % 4.
        for k_true in range(4):
            pj = np.zeros((4, 4), dtype=np.float64)
            for j in range(4):
                pj[j, (k_true + j) % 4] = 1.0
            q = tta_average(pj)
            self.assertEqual(int(np.argmax(q)), k_true)
            self.assertAlmostEqual(float(q[k_true]), 1.0, places=9)
        # Soft/non-degenerate probabilities are averaged in the same frame.
        pj = np.array(
            [
                [0.70, 0.10, 0.15, 0.05],
                [0.05, 0.70, 0.10, 0.15],  # rotated copy of the same belief
                [0.15, 0.05, 0.70, 0.10],
                [0.10, 0.15, 0.05, 0.70],
            ]
        )
        q = tta_average(pj)
        self.assertAlmostEqual(float(q[0]), 0.70, places=9)
        self.assertAlmostEqual(float(q[2]), 0.15, places=9)
        self.assertAlmostEqual(float(q.sum()), 1.0, places=9)

    def test_rotation_all_four_quarter_turns_roundtrip(self) -> None:
        img = np.arange(12 * 20 * 3, dtype=np.uint8).reshape(12, 20, 3)
        for k in range(4):
            rot = rotate_clockwise(img, k)
            back = rotate_correct(rot, k)
            self.assertTrue(np.array_equal(back, img), f"k={k}")


class TestOCR(unittest.TestCase):
    def test_digit1(self) -> None:
        self.assertEqual(_digit1("0"), ("0", True))
        self.assertEqual(_digit1(" 8 "), ("8", True))
        self.assertEqual(_digit1("D"), ("0", True))
        self.assertEqual(_digit1("I"), ("1", True))
        self.assertEqual(_digit1("S"), ("5", True))
        self.assertEqual(_digit1("10"), ("", False))
        self.assertEqual(_digit1("x"), ("", False))
        self.assertEqual(_digit1(""), ("", False))

    def test_serial_recognizer_golden(self) -> None:
        g = load_golden()
        from gas_engine import MeterEngine

        eng = MeterEngine(load_models=False)
        eng.ocr = __import__("gas_engine.ocr", fromlist=["PaddleOcrOnnx"]).PaddleOcrOnnx(
            eng.cfg.asset("ocr_det"), eng.cfg.asset("ocr_rec"), eng.cfg.asset("ocr_cls")
        )
        fixture = ROOT / g["ocr_serial"]["file"]
        self.assertTrue(fixture.exists())
        img = load_image(fixture)
        text, conf = eng.ocr.recognize_rec(np.ascontiguousarray(img))
        self.assertEqual(text, g["ocr_serial"]["raw_text"])
        self.assertAlmostEqual(conf, float(g["ocr_serial"]["conf"]), delta=5e-3)


class TestManifest(unittest.TestCase):
    def test_manifest_hashes(self) -> None:
        if not (ROOT / "assets" / "engine" / "v1" / "manifest.json").exists():
            self.skipTest("manifest not built yet")
        r = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "build_manifest.py"), "--check"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class TestPipelineIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.golden = load_golden()
        from gas_engine import MeterEngine

        cls.engine = MeterEngine()

    def test_examples_golden(self) -> None:
        for case in self.golden["pipeline"]:
            res = self.engine.analyze_path(ROOT / case["image"])
            self.assertEqual(res["status"], case["status"], case["image"])
            self.assertEqual(res["action"], case["action"], case["image"])
            self.assertEqual(res["message_code"], case["message_code"], case["image"])
            self.assertEqual(res["warnings"], case["warnings"], case["image"])
            self.assertEqual(res["image"]["orientation_applied"], case["orientation_applied"], case["image"])
            for ck in ("k", "method", "ambiguous"):
                self.assertEqual(res["image"]["orientation"].get(ck), case["orientation"].get(ck), f"{case['image']} orientation.{ck}")
            self.assertAlmostEqual(float(res["confidence"]["inference"]), float(case["confidence"]["inference"]), delta=2e-3, msg=case["image"])
            self.assertEqual(bool(res["display"].get("last_wheel_estimated")), bool(case["display"].get("last_wheel_estimated")), case["image"])
            self.assertEqual(int(res["display"].get("transition_slots", 0)), int(case["display"].get("transition_slots", 0)), case["image"])
            d, ed = res["display"], case["display"]
            self.assertEqual(d["status"], ed["status"], case["image"])
            self.assertEqual(bool(d["accepted"]), bool(ed["accepted"]), case["image"])
            self.assertEqual(d.get("digits", ""), ed["digits"], case["image"])
            self.assertEqual(d.get("value_str", ""), ed["value_str"], case["image"])
            self.assertEqual(d.get("method"), ed["method"], case["image"])
            self.assertAlmostEqual(float(d.get("ocr_conf", 0.0)), float(ed["ocr_conf"]), delta=5e-3, msg=case["image"])
            self.assertAlmostEqual(float(d.get("effective_conf", 0.0)), float(ed["effective_conf"]), delta=5e-3, msg=case["image"])
            s, es = res["serial"], case["serial"]
            self.assertEqual(s["status"], es["status"], case["image"])
            self.assertEqual(bool(s["accepted"]), bool(es["accepted"]), case["image"])
            self.assertEqual(s.get("text", ""), es["text"], case["image"])
            self.assertAlmostEqual(float(s.get("ocr_conf", 0.0)), float(es["ocr_conf"]), delta=5e-3, msg=case["image"])
            self.assertAlmostEqual(float(s.get("effective_conf", 0.0)), float(es["effective_conf"]), delta=5e-3, msg=case["image"])
            self.assertEqual(s.get("method"), es["method"], case["image"])
            self.assertEqual(s.get("filters"), es["filters"], case["image"])
            # JSON-serializable + stable structure
            json.dumps(res, ensure_ascii=False)
            for key in ("schema_version", "status", "action", "message_code", "confidence", "source", "image", "quality", "filters_applied", "detections", "display", "serial", "warnings", "versions", "timings_ms"):
                self.assertIn(key, res)
            self.assertIn(res["action"], ("accept", "review", "retry"))
            self.assertIn(res["status"], ("ok", "low_confidence", "needs_retake"))
            self.assertIn("inference", res["confidence"])

    def test_unaccepted_fields_do_not_publish_values(self) -> None:
        for case in self.golden["pipeline"]:
            res = self.engine.analyze_path(ROOT / case["image"])
            d = res["display"]
            if not d["accepted"]:
                self.assertEqual(d["value_str"], "")
                self.assertIsNone(d["value"])
                self.assertEqual(d["status"], "low_confidence")
            s = res["serial"]
            if not s["accepted"]:
                self.assertEqual(s["value_str"], "")
                self.assertIsNone(s["value"])

    def test_stateless_and_bytes_input(self) -> None:
        case = self.golden["pipeline"][0]
        p = ROOT / case["image"]
        r1 = self.engine.analyze_path(p)
        # Interleave another image to ensure no per-image state leaks.
        other = self.golden["pipeline"][-1]
        self.engine.analyze_path(ROOT / other["image"])
        r2 = self.engine.analyze_path(p)
        r3 = self.engine.analyze_bytes(p.read_bytes())
        for r in (r2, r3):
            self.assertEqual(r["status"], r1["status"])
            self.assertEqual(r["display"].get("digits"), r1["display"].get("digits"))
            self.assertEqual(r["display"].get("value_str"), r1["display"].get("value_str"))
            self.assertEqual(r["serial"].get("text"), r1["serial"].get("text"))
            self.assertEqual(r["display"].get("accepted"), r1["display"].get("accepted"))
            self.assertEqual(r["serial"].get("accepted"), r1["serial"].get("accepted"))


def _probe(state_idx: int, state_conf: float, digit: int = 5, pair: int = 3, digit_conf: float = 0.95, pair_conf: float = 0.95) -> dict:
    sp = [0.0, 0.0, 0.0]
    sp[state_idx] = float(state_conf)
    rest = (1.0 - float(state_conf)) / 2.0
    for k in range(3):
        if k != state_idx:
            sp[k] = rest
    dp = [round((1.0 - digit_conf) / 9.0, 6)] * 10
    dp[digit] = float(digit_conf)
    pp = [round((1.0 - pair_conf) / 9.0, 6)] * 10
    pp[pair] = float(pair_conf)
    idx = int(np.argmax(sp))
    return {
        "state": ("aligned", "transition", "unreadable")[idx],
        "state_idx": idx,
        "state_conf": float(sp[idx]),
        "state_probs": sp,
        "digit": str(digit),
        "digit_conf": float(dp[digit]),
        "digit_probs": dp,
        "pair": str(pair),
        "pair_conf": float(pp[pair]),
        "pair_probs": pp,
    }


MECH_CFG = {
    "align_state_min": 0.55,
    "align_digit_min": 0.40,
    "trans_state_min": 0.55,
    "pair_min": 0.60,
    "unreadable_state_min": 0.55,
    "split_share_min": 0.25,
    "split_probe_conf": 0.65,
    "split_vote_share_min": 0.20,
    "last_unreadable_as_zero": True,
}


class TestMechanicalResolution(unittest.TestCase):
    """Slot-CNN v2 rules: transitions, carry, split and last-wheel handling."""

    def test_transition_publishes_lower_digit(self) -> None:
        agg = aggregate_probe_distributions([(1.0, _probe(1, 0.96, pair=3, pair_conf=0.93))], MECH_CFG)
        w = decide_wheel(0, agg, 8, MECH_CFG)
        self.assertEqual(w["state"], "transition")
        self.assertEqual(w["resolved"], "lower")
        self.assertEqual(w["digit"], "3")
        self.assertEqual(w["lower"], 3)
        self.assertEqual(w["upper"], 4)
        self.assertEqual(w["pair"], "3->4")
        self.assertGreaterEqual(w["pair_conf"], 0.60)
        self.assertEqual(w["conf"], round(w["state_conf"] * w["pair_conf"], 4))

    def test_transition_pair_gate_rejects_uncertain_pair(self) -> None:
        # Clearly a transition, but the pair distribution is flat: never accept.
        agg = aggregate_probe_distributions([(1.0, _probe(1, 0.95, pair=3, pair_conf=0.45))], MECH_CFG)
        w = decide_wheel(0, agg, 8, MECH_CFG)
        self.assertEqual(w["state"], "transition")
        self.assertEqual(w["resolved"], "unresolved")
        self.assertEqual(w["digit"], "")
        self.assertEqual(w["reason"], "pair_low")
        wheels = [w] + [decide_wheel(i, aggregate_probe_distributions([(1.0, _probe(0, 0.98, digit=9, digit_conf=0.98))], MECH_CFG), 8, MECH_CFG) for i in range(1, 8)]
        acc = compute_display_acceptance(wheels, 8, 0.83, 0.55, MECH_CFG)
        self.assertFalse(acc["accepted"])

    def test_split_aligned_vs_transition_is_uncertain(self) -> None:
        probes = [
            (1.0, _probe(0, 0.90, digit=5, digit_conf=0.95)),
            (1.0, _probe(1, 0.90, pair=4, pair_conf=0.92)),
        ]
        agg = aggregate_probe_distributions(probes, MECH_CFG)
        self.assertTrue(agg["split"])
        self.assertGreaterEqual(agg["p_align"], 0.25)
        self.assertGreaterEqual(agg["p_trans"], 0.25)
        w = decide_wheel(2, agg, 8, MECH_CFG)
        self.assertEqual(w["state"], "uncertain")
        self.assertEqual(w["resolved"], "unresolved")
        self.assertTrue(w["split"])
        self.assertEqual(w["reason"], "split")
        wheels = [w] + [decide_wheel(i, aggregate_probe_distributions([(1.0, _probe(0, 0.98, digit=9, digit_conf=0.98))], MECH_CFG), 8, MECH_CFG) for i in range(1, 8)]
        acc = compute_display_acceptance(wheels, 8, 0.83, 0.55, MECH_CFG)
        self.assertFalse(acc["accepted"])
        self.assertTrue(acc["split"])

    def test_carry_constraint_pass_and_fail(self) -> None:
        def make_wheels(tail_digit: int, tail2: int) -> list[dict]:
            # wheel 0 transition 2->3 (lower digit 2), wheels 1..6 = 9, last = tail_digit
            # for the "old all 9" branch wheels 2..7 must all be 9; for "new all 0"
            # wheels 2..7 must all be 0.  Build both branches explicitly.
            ws = [decide_wheel(0, aggregate_probe_distributions([(1.0, _probe(1, 0.96, pair=2, pair_conf=0.92))], MECH_CFG), 8, MECH_CFG)]
            ws += [decide_wheel(i, aggregate_probe_distributions([(1.0, _probe(0, 0.98, digit=tail_digit, digit_conf=0.98))], MECH_CFG), 8, MECH_CFG) for i in range(1, 7)]
            ws.append(decide_wheel(7, aggregate_probe_distributions([(1.0, _probe(0, 0.98, digit=tail2, digit_conf=0.98))], MECH_CFG), 8, MECH_CFG))
            return ws

        # Before carry: ...2->3 | 9 9 9 9 9 9 -> valid.
        ws_ok = make_wheels(9, 9)
        self.assertTrue(apply_carry_constraint(ws_ok, 8))
        self.assertTrue(ws_ok[0]["carry_ok"])
        acc_ok = compute_display_acceptance(ws_ok, 8, 0.80, 0.50, MECH_CFG)
        self.assertTrue(acc_ok["accepted"])
        self.assertEqual(acc_ok["digits"], "29999999")

        # After carry: ...2->3 | 0 0 0 0 0 0 -> valid.
        ws_new = make_wheels(0, 0)
        self.assertTrue(apply_carry_constraint(ws_new, 8))
        self.assertTrue(ws_new[0]["carry_ok"])
        acc_new = compute_display_acceptance(ws_new, 8, 0.80, 0.50, MECH_CFG)
        self.assertTrue(acc_new["accepted"])
        self.assertEqual(acc_new["digits"], "20000000")

        # Inconsistent tail (e.g. ...2->3 | 9 9 9 9 9 4) -> transition vetoed.
        ws_bad = make_wheels(9, 4)
        self.assertFalse(apply_carry_constraint(ws_bad, 8))
        self.assertFalse(ws_bad[0]["carry_ok"])
        self.assertEqual(ws_bad[0]["resolved"], "unresolved")
        self.assertEqual(ws_bad[0]["reason"], "carry_mismatch")
        acc_bad = compute_display_acceptance(ws_bad, 8, 0.80, 0.50, MECH_CFG)
        self.assertFalse(acc_bad["accepted"])

    def test_last_wheel_unreadable_resolves_zero_with_flag(self) -> None:
        wheels = [decide_wheel(i, aggregate_probe_distributions([(1.0, _probe(0, 0.97, digit=i + 1, digit_conf=0.96))], MECH_CFG), 8, MECH_CFG) for i in range(7)]
        last = decide_wheel(7, aggregate_probe_distributions([(1.0, _probe(2, 0.97))], MECH_CFG), 8, MECH_CFG)
        self.assertEqual(last["state"], "unreadable")
        self.assertEqual(last["resolved"], "estimated_zero")
        self.assertEqual(last["digit"], "0")
        self.assertTrue(last["last_wheel_estimated"])
        wheels.append(last)
        acc = compute_display_acceptance(wheels, 8, 0.83, 0.55, MECH_CFG)
        self.assertTrue(acc["accepted"])
        self.assertEqual(acc["digits"], "12345670")
        self.assertTrue(acc["last_wheel_estimated"])
        self.assertTrue(acc["resolved_all"])

    def test_non_last_unreadable_rejects_7_digit_slot_reading(self) -> None:
        wheels = []
        for i in range(8):
            if i == 3:
                wheels.append(decide_wheel(i, aggregate_probe_distributions([(1.0, _probe(2, 0.97))], MECH_CFG), 8, MECH_CFG))
            else:
                wheels.append(decide_wheel(i, aggregate_probe_distributions([(1.0, _probe(0, 0.97, digit=7, digit_conf=0.96))], MECH_CFG), 8, MECH_CFG))
        self.assertEqual(wheels[3]["resolved"], "unresolved")
        self.assertEqual(wheels[3]["digit"], "")
        self.assertFalse(wheels[3]["last_wheel_estimated"])
        acc = compute_display_acceptance(wheels, 8, 0.83, 0.55, MECH_CFG)
        self.assertFalse(acc["accepted"])
        self.assertFalse(acc["resolved_all"])
        self.assertEqual(acc["digits"], "777?7777")

        # Disabling the last-wheel-zero rule makes an unreadable last wheel fail too.
        cfg_no_zero = dict(MECH_CFG, last_unreadable_as_zero=False)
        last = decide_wheel(7, aggregate_probe_distributions([(1.0, _probe(2, 0.97))], cfg_no_zero), 8, cfg_no_zero)
        self.assertEqual(last["resolved"], "unresolved")
        self.assertFalse(last["last_wheel_estimated"])

    def test_mean_and_min_confidence_gates(self) -> None:
        wheels = [decide_wheel(i, aggregate_probe_distributions([(1.0, _probe(0, 0.95, digit=1, digit_conf=0.95))], MECH_CFG), 8, MECH_CFG) for i in range(8)]
        self.assertTrue(compute_display_acceptance(wheels, 8, 0.83, 0.55, MECH_CFG)["accepted"])
        self.assertFalse(compute_display_acceptance(wheels, 8, 0.96, 0.55, MECH_CFG)["accepted"])
        self.assertFalse(compute_display_acceptance(wheels, 8, 0.83, 0.96, MECH_CFG)["accepted"])


class TestConfidenceBand(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from gas_engine import MeterEngine

        cls.base_cfg = yaml.safe_load((ROOT / "configs" / "engine.yaml").read_text())
        cls.engine = MeterEngine()

    def test_ambiguous_orientation_never_ok(self) -> None:
        blank = np.full((480, 640, 3), 128, dtype=np.uint8)
        res = self.engine.analyze_array(blank, source="blank")
        ori = res["image"]["orientation"]
        self.assertTrue(bool(ori.get("ambiguous")), ori)
        self.assertNotEqual(res["status"], "ok")
        self.assertEqual(res["status"], "needs_retake")
        self.assertEqual(res["action"], "retry")
        self.assertIn("orientation_ambiguous", res["warnings"])
        self.assertEqual(res["display"]["value_str"], "")
        self.assertIsNone(res["display"]["value"])

    def test_retry_band_suppresses_published_values(self) -> None:
        from gas_engine import MeterEngine

        cfg = yaml.safe_load(yaml.dump(self.base_cfg))
        cfg["confidence"]["retry_below"] = 0.999
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "engine_retry.yaml"
            p.write_text(yaml.safe_dump(cfg, sort_keys=False))
            eng = MeterEngine(p)
            res = eng.analyze_path(ROOT / "example" / "20261208_151536.jpg")
        self.assertLess(float(res["confidence"]["inference"]), 0.999)
        self.assertLess(float(res["confidence"]["inference"]), float(res["confidence"]["retry_below"]))
        self.assertEqual(res["status"], "needs_retake")
        self.assertEqual(res["action"], "retry")
        self.assertEqual(res["message_code"], "retry_low_confidence")
        self.assertIn("inference_low_confidence", res["warnings"])
        for field in ("display", "serial"):
            f = res[field]
            self.assertFalse(f["accepted"], field)
            self.assertEqual(f["value_str"], "", field)
            self.assertIsNone(f["value"], field)
            self.assertNotEqual(f["status"], "ok", field)
        self.assertEqual(res["confidence"]["inference"], min(res["confidence"]["orientation"], res["confidence"]["display"]))

    def test_accepted_band_sets_accept_action(self) -> None:
        res = self.engine.analyze_path(ROOT / "example" / "20261208_151536.jpg")
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["action"], "accept")
        self.assertEqual(res["message_code"], "accept")
        self.assertGreaterEqual(float(res["confidence"]["inference"]), float(res["confidence"]["retry_below"]))
        self.assertTrue(res["display"]["accepted"])
        self.assertTrue(res["serial"]["accepted"])


class TestSlotCNN(unittest.TestCase):
    def test_slot_cnn_golden(self) -> None:
        g = load_golden()
        if not g.get("slot_cnn"):
            self.skipTest("no slot CNN golden")
        model = ROOT / "assets" / "engine" / "v1" / "slot_digit_cnn.onnx"
        if not model.exists():
            self.skipTest("slot CNN model missing")
        import onnxruntime as ort

        sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        x = np.zeros((1, 1, 48, 40), dtype=np.float32)
        x[0, 0, 8:40, 17:23] = 1.5
        names = [o.name for o in sess.get_outputs()]
        ys = sess.run(names, {sess.get_inputs()[0].name: x})
        by_name = dict(zip(names, ys))
        self.assertEqual(sorted(names), sorted(g["slot_cnn"]["logits"].keys()))
        for name in names:
            y = by_name[name][0]
            self.assertEqual(int(np.argmax(y)), int(g["slot_cnn"]["argmax"][name]))
            for a, b in zip(y, g["slot_cnn"]["logits"][name]):
                self.assertAlmostEqual(float(a), float(b), delta=1e-3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
