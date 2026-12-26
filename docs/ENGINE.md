# Standalone gas-meter OCR engine (v1)

Reference implementation of the approved on-device architecture: EXIF/orientation
correction → OpenCV quality analysis and conditional enhancement → YOLO detector
`v3_960` → padded crops → PaddleOCR/PP-OCRv5 mobile ONNX with a mechanical-wheel slot
reader and slot-digit CNN shortlist → conservative validation → stable JSON.

The engine core (`gas_engine/`) is stateless per image and has no UI/server dependency.
Everything is ONNX Runtime + OpenCV; Python/PaddleOCR is only used here for reference
inference and evaluation. A native mobile wrapper is still required on the target app.

## Quick start

```bash
# single image, pretty JSON
.venv/bin/python scripts/engine_cli.py example/20261208_151536.jpg --pretty

# batch -> JSONL (one object per line)
.venv/bin/python scripts/engine_cli.py --jsonl --output out.jsonl path/to/images/

# Python API (stateless per image)
.venv/bin/python -c "from gas_engine import MeterEngine; import json; print(json.dumps(MeterEngine().analyze_path('example/20261208_152403.jpg'), ensure_ascii=False, indent=2))"
```

`MeterEngine.analyze_path`, `.analyze_bytes` and `.analyze_array(BGR uint8)` return a JSON-
serializable dict and keep no per-image state. `scripts/engine_cli.py` returns one object
for one input and a list for batches (or JSONL with `--jsonl`); per-file failures become
`status: "error"` in batch mode.

## Assets and configuration

Assets live in `assets/engine/v1/` and are described with SHA-256 hashes, input/output
shapes, opsets and licenses in `assets/engine/v1/manifest.json`:

```bash
.venv/bin/python scripts/build_manifest.py          # rebuild hashes/specs
.venv/bin/python scripts/build_manifest.py --check  # verify current files/config hash
```

| model | role | input | output |
|---|---|---|---|
| `detector_v3_960.onnx` | region detector (one-to-many, engine-side decode + NMS) | RGB float32 `[1,3,960,960]` /255, gray-114 letterbox | `[1,6,18900]`: `cx,cy,w,h,score_display,score_serial` in letterbox pixels |
| `orientation_4class.onnx` | image orientation classifier | RGB float32 `[1,3,192,192]`, squash resize, `(x/255-0.5)/0.5` | logits `[1,4]` for clockwise stored rotation 0/90/180/270° |
| `ppocr_v5_det_mobile.onnx` | optional whole-line display fallback detector | dynamic RGB image | PP-OCRv5 boxes |
| `ppocr_v5_en_rec_mobile.onnx` | single-line recognizer (serial, wheel slots, fallback) | dynamic RGB line crop | text + confidence |
| `ppocr_cls_mobile.onnx` | PP-OCR text-line orientation classifier | — | reserved, not invoked (disabled to save latency) |
| `slot_digit_cnn.onnx` | tiny 10-class per-wheel digit CNN (grid shortlist only) | grayscale float32 `[N,1,48,40]`, per-slot `(x-mean)/(std+0.06)` clipped `[-4,4]` | logits `[N,10]` |

All tunable thresholds live in `configs/engine.yaml` (config hash is recorded in the
manifest). Detector input is **RGB** letterboxed with fill 114 and `/255`; OCR crops are
BGR internally and handed to RapidOCR's PP-OCRv5 wrapper. The detector's opset is 20
(verify the selected ORT Mobile build supports it); orientation is opset 17.

## Output contract (`schema_version: "1.0"`)

Top-level keys: `status`, `source`, `image`, `quality`, `filters_applied`,
`detector_filters`, `detections`, `display`, `serial`, `warnings`, `versions`,
`timings_ms`.

* `status`: `ok` only when display and serial are both accepted; `needs_retake` when the
  display box is missing; otherwise `low_confidence`.
* `image.orientation_applied`: counter-clockwise correction degrees (0/90/180/270) applied
  to the stored image; `image.orientation` includes model probabilities/confidence and
  `method` (`classifier` or `ocr_fallback`).
* `detections`: at most one top box per class (`display`, `serial`) after per-class NMS,
  in upright-image pixels and normalized coordinates.
* `display`: `status` (`ok`/`low_confidence`/`missing`), `accepted`, `digits` (raw 7–8
  digit keypad string when available), `value_str` (decimal-formatted reading, 3 decimal
  places), `value` (float), `text`, `ocr_conf`, `effective_conf`, `method`, `filters`,
  `valid`, up to 5 `candidates`, and `crop_quality`. `slot_grid`/`min_slot_conf` are
  present for mechanical-slot reads.
* `serial`: `status`, `accepted`, `raw_text`, `text`/`digits` (normalized printed digits),
  `value_str`, `value`, `ocr_conf`, `effective_conf`, `method`, `filters`, `valid`,
  `candidates`, `crop_quality`.
* **Unaccepted fields never publish a value**: `value_str` is `""` and `value` is `null`
  when `accepted` is false; normalized candidates stay in `digits`/`text`/`candidates`.
  A `low_confidence` display still keeps normalized `digits`/`candidates` for review, but
  `value_str`/`value` are empty.
* `quality.flags`: `dark`, `bright`, `low_contrast`, `blurry`, `noisy`, `glare`, `low_res`
  with metrics on a max-side-640 copy. `filters_applied` records the operations actually
  used for detector/display/serial.

## Pipeline details

1. **Decode + EXIF**: PIL `ImageOps.exif_transpose`, converted to BGR uint8.
2. **Orientation**: 4-class classifier; if confidence `< 0.60`, rare OCR fallback tries
   rotations and accepts a confident digit-valid serial read (`>= 0.88`). Correction is
   counter-clockwise `k*90°` (`rotate_correct`).
3. **Quality**: `analyze_quality` computes luma/contrast/blur/noise/glare metrics; flags
   are the only trigger for adaptive rescue/filter variants (raw is always tried first).
4. **Detection**: `v3_960` raw, then conditional rescue ops if display is missing/low
   (`< 0.55`) or serial missing; optional fixed enhancement is ablation-only. Per-class
   NMS IoU 0.70, confidence threshold 0.25, top-1 per class.
5. **Crops**: display padded 10% per side; serial padded 12% horizontally and 30%
   vertically; upscaled when the crop's shorter side is `< 72 px` (max 3×).
6. **Display OCR**:
   - Mechanical wheel reader: 8 slots, coarse grids x_starts `[0.05,0.065,0.08,0.095]` ×
     spans `[0.84,0.88,0.92]`; the slot CNN scores all 12 grids in one batch, PP-OCR reads
     the top 2 grids, then weak slots are retried with a bounded variant list. A field is
     accepted only from PP-OCR slot confidences (mean ≥ 0.83, min ≥ 0.55, all 8 slots
     valid, 8 digits, effective confidence ≥ 0.70). The CNN alone can never accept.
   - Whole-line fallback: rec-only on tight/padded crops (raw + one cheap variant);
     only an 8-digit raw read at effective confidence ≥ 0.88 can accept. Filtered line
     reads are provisional candidates only. Full det+rec is a last resort when no valid
     candidate exists.
7. **Serial OCR**: rec-only on the padded crop with raw + bounded adaptive variants;
   `clean_serial` strips label fragments, maps conservative digit confusions and requires
   8–16 digits with high digit ratio/low substitutions; accepted when effective
   confidence ≥ 0.80.
8. **Warnings**: emitted for low-confidence orientation/display/serial, missing display/
   serial, OCR fallback, unavailable models, etc.

## Evaluation and ground truth

```bash
# bootstrap/refresh auto OCR GT and review crops for the 112 test images
.venv/bin/python scripts/make_ocr_gt.py

# human verification UI (separate from detector label panel on 8765)
.venv/bin/python scripts/review_ocr_gt.py --port 8766
# -> http://127.0.0.1:8766 ; saves confirmed labels atomically to data/gt/ocr_gt.json

# full evaluation + calibration ablation
.venv/bin/python scripts/eval_engine.py
.venv/bin/python scripts/eval_engine.py --only-ablation
.venv/bin/python scripts/eval_engine.py --skip-ablation
```

Reports: `reports/engine/eval_engine.json`, `reports/engine/ablation.json`,
`reports/engine/onnx_parity.json`, `reports/engine/orientation_metrics.json`,
`reports/engine/slot_classifier_metrics.json`.

Evidence quality is reported strictly separately:

* **Detector box metrics** vs human-annotated v3 labels; detector boxes are mapped into
  the upright frame before IoU. Split is stratified 57 calibration / 55 holdout test
  images (seed fixed); thresholds were calibrated on calibration only.
* **Orientation synthetic consistency**: accuracy on 90/180/270° synthetic rotations of
  each test image relative to its own base prediction, plus agreement with OCR-mined
  pseudo-labels (sanity check, not human truth).
* **OCR vs auto-GT**: `data/gt/ocr_gt.json` auto labels are produced by the same engine,
  so these numbers are provisional consistency/coverage checks, **not human accuracy**.
* **OCR vs reviewed GT**: populated only from human-confirmed fields in the review UI;
  until review is complete the report says `available: false` / pending rather than
  fabricating accuracy. Filename numbers (A/B source IDs) are never used as serial GT.

### Results (v1, 112 test images: 19 A / 21 B / 72 E)

All metrics below are from `reports/engine/eval_engine.json`; **human-verified OCR GT is
still pending (0 confirmed fields)**, so OCR-vs-auto-GT numbers are self-referential.

| Split | n | Det display R@.5 / R@.75 / mIoU / FP | Det serial R@.5 / R@.75 / mIoU / FP | Orientation synthetic acc | Status (ok / low_conf / needs_retake) |
|---|---|---|---|---|---|
| calibration | 57 | 0.9825 / 0.9649 / 0.9002 / 0 | 0.7843 / 0.6863 / 0.8091 / 4 | 0.9825 | 5 / 51 / 1 |
| holdout | 55 | 0.9636 / 0.8909 / 0.8960 / 0 | 0.8261 / 0.6304 / 0.8146 / 4 | 0.9273 | 6 / 47 / 2 |
| **overall** | **112** | **0.9732 / 0.9286 / 0.8981 / 0** | **0.8041 / 0.6598 / 0.8118 / 8** | **0.9554** | **11 / 98 / 3** |

Detector FP counts include both low-IoU boxes on GT-present images and boxes on
GT-absent serial images (4 + 4 overall). Orientation: all 112 classified by the
classifier (no fallback); pseudo-label agreement 0.9412 calibration / 0.9130 holdout
(high-confidence pseudo agreement 1.0 / 0.9714); stored rotations 0°=99, 180°=11,
270°=2. Classifier checkpoint itself: val acc 0.9841, held-out synthetic rotation acc
0.9965 (`reports/engine/orientation_metrics.json`).

| Auto-GT signal (provisional) | Accepted | Rate | Precision vs auto-GT | Accepted wrong | Provisional accuracy |
|---|---|---|---|---|---|
| Display (overall) | 16 | 14.29% | 1.0000 | 0 | 0.8482 (95/112) |
| Serial (overall) | 66 | 58.93% | 1.0000 | 0 | 1.0000 (78/78 evaluable) |
| End-to-end `ok` | 11 | 9.82% | 1.0000 | 0 (false-confident 0) | — |

Latency (CPU x86_64 reference, ONNX Runtime, warm, first image excluded; includes Python
overhead): overall mean total 1023.0 ms, median 724.1 ms, p95 2572.9 ms (orientation mean
30.6, quality 16.7, detect 83.9, display OCR mean 875.2 / median 590.6 / p95 2437.9,
serial 16.5). Calibration mean 1093.0 / median 740.5; holdout mean 926.0 / median 678.5.
Ablation adaptive mean 1077.3 / median 716.8. Full per-stage and per-split breakdown:
`reports/engine/eval_engine.json`, `reports/engine/ablation.json`.

### Ablation (calibration split, 57 images; `reports/engine/ablation.json`)

`raw` disables adaptive/fixed filters, slot variants/CNN and line fallback; `fixed` applies
unconditional CLAHE 2.0 to detector/serial/display slots (no CNN); `adaptive` is the default
config. Values below are against the same provisional auto-GT, so treat accuracy as
consistency/coverage; the key signal is that unconditional CLAHE produces false accepts.

| Variant | Mean / median total ms | Display accepted (prec, wrong) | Serial accepted (prec, wrong) | E2E ok (false-confident) |
|---|---|---|---|---|
| raw | 798.0 / 803.6 | 2 (1.00, 0) | 0 (—, 0) | 0 (0) |
| fixed | 1633.8 / 1644.7 | 3 (0.33, 2) | 35 (0.94, 2) | 3 of 57 (2) |
| adaptive | 1077.3 / 716.8 | 8 (1.00, 0) | 38 (1.00, 0) | 5 of 57 (0) |

## Parity, golden and tests

```bash
python3 scripts/check_onnx_parity.py          # system Python (torch) + engine venv ORT
.venv/bin/python scripts/build_manifest.py    # rebuild manifest after model freeze
.venv/bin/python scripts/build_manifest.py --check
.venv/bin/python scripts/make_golden.py       # regenerate tests/golden.json + fixture
.venv/bin/python -m unittest discover -s tests -v
```

Parity writes `reports/engine/onnx_parity.json` (`all_pass` true only when detector decoded
top boxes/scores, orientation logits and slot CNN logits agree within thresholds).

## Mobile handoff (C++/Kotlin/Swift)

The reference logic is intentionally portable: numpy/OpenCV/PIL steps map 1:1 to mobile
OpenCV + ONNX Runtime Mobile; no Python/PaddlePaddle is needed at runtime.

* **Models**: ship the six files in `assets/engine/v1/` (or an ORT Mobile optimized build)
  and record the manifest/config hash in app assets. Prefer validating each model with
  ORT Mobile on target hardware before replacing files. Licenses are listed per model in
  `manifest.json` (YOLO detector AGPL-3.0; PP-OCR models Apache-2.0; project models).
* **Preprocessing**: implement EXIF transpose, OpenCV rotate rules, quality metrics on a
  max-side-640 INTER_AREA downscale, CLAHE on LAB L-channel, bilateral, unsharp with
  Gaussian sigma, gamma LUT `(i/255)^gamma*255`, and crop padding exactly as in
  `gas_engine/preprocess.py`, `quality.py`, `crop.py`, `image_io.py`.
* **Orientation**: squash resize RGB to 192×192 INTER_AREA, normalize to `[-1,1]`, expect
  4 logits; class `k` = clockwise stored rotation, apply CCW `k*90°`. Low-confidence OCR
  fallback is optional on mobile but must use the same serial crop/rec-only logic.
* **Detector**: letterbox with scale `min(960/w, 960/h)`, right/bottom resize, centered
  pad with 114, RGB/255, NCHW; output `[1,6,18900]`; decode per class with confidence
  0.25, IoU 0.70 NMS and top-1 per class. Do not use an end-to-end NMS-free export.
* **OCR**: PP-OCRv5 mobile det/rec via ONNX Runtime (rec-only batching for lines/slots).
  Mechanical reader geometry and 12-grid/CNN-shortlist schedule are in `ocr.py`; keep the
  conservative acceptance rules in `configs/engine.yaml` and `pipeline.py`.
* **Latency**: measurements here are CPU x86_64 reference timings and include Python
  overhead. Profile per-stage latency and memory on the target phone (NNAPI/CoreML/ORT
  threading); p95 is dominated by images that reach display slot/line fallback.
* **Known limits**: OCR acceptance is deliberately strict (many fields stay
  `low_confidence` instead of publishing wrong values); red wheel readability limits
  display reads; human-verified OCR accuracy is pending review of all 112 test images;
  a native wrapper, device benchmark and any quantization work remain for the app team.
