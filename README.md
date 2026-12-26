# Gas meter OCR - YOLO26n region detector

First stage of the gas-meter OCR pipeline: detect the two regions that OCR needs.

- `display` (class 0): the consumption reading window
- `serial` (class 1): the meter serial number

## Dataset

`scripts/prepare_dataset.py` builds a unified dataset from the Roboflow zips in `dataset/`:

| source | zip | mapping |
|---|---|---|
| A | `Gas meter recognition.v3i.yolo26.zip` | `GasMeter` -> display, `SerialNumber` -> serial |
| B | `Gas Meter.v2-roboflow-instant-1--eval-.yolo26.zip` | `meter_display` -> display, `serial_number` -> serial; `gas_meter` and `Readings` dropped |

Output: `data/processed/gas_meter_det/` with `images/`, `labels/`, `data.yaml`, `metadata.json`.
Original Roboflow splits are kept; near-duplicate images spanning splits are collapsed into one split.

## Training

```bash
python scripts/prepare_dataset.py
python scripts/train.py --config configs/train_baseline.yaml
# optional experiments
python scripts/train.py --config configs/train_baseline.yaml --imgsz 960 --batch 8 --name imgsz960
python scripts/train.py --config configs/train_baseline.yaml --freeze 10 --name freeze10
```

`yolo26n.pt` is fine-tuned with a new 2-class head created automatically by Ultralytics
(backbone, neck and box-regression branches are transferred from COCO weights).
Best weights are archived to `models/trained/<name>_best.pt`.

## Evaluation and charts

```bash
python scripts/evaluate.py --weights models/trained/baseline_640_best.pt
python scripts/predict.py --weights models/trained/baseline_640_best.pt
python scripts/make_charts.py --run-dir runs/detect/baseline_640
```

Outputs per model: `reports/<model>/metrics.json`, `reports/<model>/summary.md`, `reports/<model>/charts/`.
Top-level comparison: `reports/summary.md`, `reports/charts/`.

```bash
python scripts/compare_models.py
```

## Results (v2 test split, 40 images, source-B labels human-verified)

Final model: **`models/trained/v3_960_best.pt`**, fine-tuned from `v2_960_best.pt` on
dataset v3 (v2 + the human-reviewed `example/` photos). On the clean 40-image v2 test
split (19 A + 21 B, one-to-many head):

| model | mAP50 | mAP50-95 | Precision | Recall | display AP50 | serial AP50 |
|---|---|---|---|---|---|---|
| baseline 640 (A+B noisy labels) | 0.346 | 0.180 | 0.418 | 0.396 | 0.394 | 0.299 |
| imgsz 960 (A+B noisy labels) | 0.375 | 0.183 | 0.390 | 0.493 | 0.515 | 0.236 |
| A-only 960 (clean A only) | 0.736 | 0.479 | 0.784 | 0.718 | 0.987 | 0.485 |
| v2 960 (A + corrected B) | 0.755 | 0.474 | 0.842 | 0.732 | 0.991 | 0.520 |
| **v3 960 (+ 580 reviewed example photos)** | **0.766** | **0.476** | **0.841** | **0.788** | **0.991** | **0.541** |

Per source (v2 test, one-to-many):

| model | source A mAP50 | source B mAP50 | source B mAP50-95 | B serial P / R |
|---|---|---|---|---|
| baseline 640 | 0.812 | 0.066 | 0.020 | 0.379 / 0.343 |
| imgsz 960 | 0.769 | 0.100 | 0.024 | 0.309 / 0.429 |
| A-only 960 | 0.780 | 0.700 | 0.539 | 0.602 / 0.486 |
| **v2 960** | **0.773** | **0.745** | **0.531** | **0.694 / 0.514** |

v2_960 e2e head: mAP50 0.735 / mAP50-95 0.459. At operational conf=0.25: one2many
P 0.842 / R 0.732, e2e P 0.800 / R 0.705.
Serial number is still the bottleneck (display AP50 0.991 vs serial AP50 0.520; serial
median area is only 0.75% of the image and many B images simply have no legible serial).
Next steps: P2 small-object head, more real target-meter data, higher-resolution serial crops.

### v3: fine-tune with the reviewed `example/` photos

All 758 example photos were reviewed in the panel (553 approved, 205 corrected).
`scripts/build_v3.py` collapses 34 exact duplicate copies (`name(1).jpg`) and splits the
724 unique photos 80/10/10 (train 580 incl. 9 empty background images, val 72, test 72,
seed 42). Dataset v3: train 1054 (A 321, B 153, E 580), val 173, test 112 (A 19, B 21, E 72).

```bash
python scripts/build_v3.py
python scripts/train.py --config configs/train_v3.yaml   # 80 epochs, init from v2_960_best.pt, best epoch 63
python scripts/evaluate.py --weights models/trained/v3_960_best.pt \
  --data data/processed/gas_meter_det_v3/data.yaml --imgsz 960 --run-name v3_960 --out reports/v3_960
python scripts/evaluate.py --weights models/trained/v3_960_best.pt \
  --data data/processed/gas_meter_det_v2/data.yaml --imgsz 960 --run-name v3_on_v2test --out reports/v3eval/v2test
python scripts/evaluate.py --weights models/trained/v2_960_best.pt \
  --data data/processed/gas_meter_det_v3/data.yaml --imgsz 960 --run-name v2_960 --out reports/v3eval/v2_960
python scripts/compare_v3.py
```

v3 on its 112-image test: one-to-many mAP50 **0.913** / mAP50-95 **0.678**,
P **0.934** / R **0.911**; e2e mAP50 0.883 / 0.651. Example test (72 held-out
photos): serial AP50 **0.984** vs 0.843 for v2_960, mAP50 0.984 vs 0.914.
On the untouched v2 test (40) v3 keeps quality (mAP50 0.766 vs 0.755) and improves
recall to 0.788 vs 0.732. Val: mAP50 0.819 / mAP50-95 0.586 (best epoch 63).

Full tables and notes: `reports/v3_summary.md`, `reports/v3_960/summary.md`,
`reports/v2_summary.md`, `reports/v2_960/summary.md`.
Charts: `reports/charts/v3_vs_v2_comparison.png`, `reports/charts/v2_test_comparison.png`,
`reports/charts/label_fix_B_before_after.png`, `reports/v3_960/charts/`.

> The earlier full-test table (baseline 0.614 / imgsz960 0.653) was computed against the
> noisy Roboflow-Instant B test labels and is not comparable with the clean v2 test.

## Source-B label noise and repair workflow

Source B (`Gas Meter.v2-roboflow-instant-1--eval-`) is auto-labeled and inconsistent:
74% of images have at least one box larger than 15% of the image, 39.4% of images that
have both boxes have display/serial overlap (IoU > 0.3), and some images have
duplicate/missing serial boxes.

Phase 0 (done) - clean A-only teacher and control experiment:

```bash
python scripts/build_a_only.py
python scripts/train.py --config configs/train_baseline.yaml \
  --data data/processed/gas_meter_det_A/data.yaml --imgsz 960 --batch 8 --epochs 100 --name A_only_960
python scripts/evaluate.py --weights models/trained/A_only_960_best.pt \
  --data data/processed/gas_meter_det_A/data.yaml --imgsz 960 --out reports/A_only_960
python scripts/compare_phase0.py
```

On the clean A-test subset (19 images), the A-only teacher beats the A+B models in
precision (0.956 vs 0.801) and mAP50-95 (0.449 vs 0.425); see `reports/phase0_A_only.md`.

Phase 1 (done) - pre-label B with the A-only teacher:

```bash
python scripts/prelabel_B.py --weights models/trained/A_only_960_best.pt --imgsz 960
# -> data/labeling/B/prelabels.json (214 images: 61 auto, 153 need review)
```

Phase 2 (human in the loop) - local review UI (stdlib only):

```bash
python scripts/review_labels.py --port 8765   # open http://127.0.0.1:8765
```

See `data/labeling/B/README.md` for the review instructions. Edits are saved to
`data/labeling/B/review.json`. All 61 val/test B images must be reviewed; flagged train
images are the rest of the `mandatory` queue (153 images total).

Extra `example/` photos in the same panel (tab «نمونه‌ها» / `?ds=example`):

```bash
python scripts/prelabel_examples.py --weights models/trained/v2_960_best.pt --imgsz 960
# -> data/labeling/example/prelabels.json (758 images, saved separately to review.json)
python scripts/review_labels.py --port 8765   # http://127.0.0.1:8765/?ds=example
```

758 real target-domain photos are pre-labeled by `v2_960` (354 without flags, 404 flagged:
low-conf serial 240, no serial 160, no display 9, low-conf display 5). Review corrections
are stored in `data/labeling/example/review.json` and do not touch the B dataset.
Details: `data/labeling/example/README.md`.

Phase 3 (done) - build dataset v2 (A + corrected B) and retrain:

```bash
python scripts/apply_B_review.py              # -> data/processed/gas_meter_det_v2/
python scripts/train.py --config configs/train_baseline.yaml \
  --data data/processed/gas_meter_det_v2/data.yaml --imgsz 960 --batch 8 --epochs 100 --name v2_960
python scripts/evaluate.py --weights models/trained/v2_960_best.pt --data data/processed/gas_meter_det_v2/data.yaml \
  --imgsz 960 --run-name v2_960 --out reports/v2_960
python scripts/predict.py --weights models/trained/v2_960_best.pt --imgsz 960 --out reports/v2_960
python scripts/make_charts.py --run-dir runs/detect/v2_960 --metrics reports/v2_960/metrics.json --out reports/v2_960
# re-evaluate earlier models on the clean v2 test:
python scripts/evaluate.py --weights models/trained/imgsz960_best.pt --data data/processed/gas_meter_det_v2/data.yaml \
  --imgsz 960 --run-name v2_imgsz960 --out reports/v2eval/imgsz960
python scripts/evaluate.py --weights models/trained/baseline_640_best.pt --data data/processed/gas_meter_det_v2/data.yaml \
  --imgsz 640 --run-name v2_baseline_640 --out reports/v2eval/baseline_640
python scripts/evaluate.py --weights models/trained/A_only_960_best.pt --data data/processed/gas_meter_det_v2/data.yaml \
  --imgsz 960 --run-name v2_A_only_960 --out reports/v2eval/A_only_960
python scripts/compare_v2.py                  # -> reports/v2_summary.md + charts/v2_test_comparison.png
```

All 214 source-B images were reviewed in the local UI (101 approved, 113 corrected).
Dataset v2: train 474 (A 321, B 153), val 101 (A 61, B 40), test 40 (A 19, B 21).
B label quality before -> after: display median area 24.8% -> 2.36%, serial
21.27% -> 0.75%, display/serial overlap >0.3 IoU 39.4% -> 0%, images with a box >15%
73.8% -> 0.5%. Full report: `data/processed/gas_meter_det_v2/label_report.json`.

## Export

```bash
python scripts/export.py --weights models/trained/v3_960_best.pt --format onnx --imgsz 960
python scripts/export.py --weights models/trained/v3_960_best.pt --format onnx --imgsz 960 --end2end
```

Final exports: `models/exported/v3_960_best.onnx` (one-to-many, output `[1,6,18900]`) and
`models/exported/v3_960_best_e2e.onnx` (NMS-free, output `[1,300,6]`), input `[1,3,960,960]`.
Earlier exports: `v2_960_best*.onnx`, `imgsz960_best*.onnx`.

---

# Standalone gas-meter OCR engine (v1)

On-device-oriented, stateless OCR engine built on top of the `v3_960` detector:
EXIF/orientation correction → OpenCV quality analysis and conditional filtering →
YOLO ONNX detector → padded display/serial crops → PaddleOCR PP-OCRv5 mobile ONNX
(mechanical-wheel slot reader + slot-digit CNN shortlist + conservative whole-line
fallback) → validated JSON. Runtime is ONNX Runtime + OpenCV only.

```bash
.venv/bin/python scripts/engine_cli.py example/20261208_151536.jpg --pretty
.venv/bin/python scripts/build_manifest.py --check
.venv/bin/python scripts/make_ocr_gt.py
.venv/bin/python scripts/review_ocr_gt.py --port 8766   # http://127.0.0.1:8766
.venv/bin/python scripts/eval_engine.py --skip-ablation
.venv/bin/python scripts/eval_engine.py --only-ablation
.venv/bin/python -m unittest discover -s tests -v
python3 scripts/check_onnx_parity.py                    # system Python has PyTorch
```

Key paths:

- `gas_engine/` — reference engine (`pipeline.py`, `detector.py`, `orientation.py`,
  `quality.py`, `preprocess.py`, `crop.py`, `ocr.py`, `slot_cnn.py`, `postprocess.py`).
- `configs/engine.yaml` — all thresholds and acceptance rules.
- `assets/engine/v1/` — six ONNX assets + `manifest.json` (hashes, shapes, opsets, roles).
- `reports/engine/` — `eval_engine.json`, `ablation.json`, `onnx_parity.json`,
  `orientation_metrics.json`, `slot_classifier_metrics.json`.
- `data/gt/ocr_gt.json` — provisional auto OCR GT for the 112 test images plus review
  crops; `scripts/review_ocr_gt.py` saves human-confirmed fields here.
- `docs/ENGINE.md` — full output contract, evaluation evidence policy, results and
  mobile handoff notes (ORT Mobile / OpenCV mapping, thresholds, limitations).

Only `display`/`serial` fields that pass conservative validation are `accepted` with
published `value_str`/`value`; unaccepted fields remain `low_confidence` with provisional
`digits`/candidates and empty values. Human-verified OCR accuracy is reported separately
from the self-referential auto-GT metrics once review is completed.
