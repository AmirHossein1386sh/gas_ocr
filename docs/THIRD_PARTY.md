# Third-party components and licenses

This repository bundles the following third-party binaries/assets. Verify license texts
against the original distributions before any redistribution (in particular the AGPL-3.0
detector asset — see the warning in `README.md` of the reference project).

## Models (`python_app/assets/engine/v1/`)

Copied verbatim from the reference project's `assets/engine/v1/`.

| Asset | Role | Source | License |
|---|---|---|---|
| `detector_v3_960.onnx` | Gas-meter display/serial detector (YOLO26 one-to-many head, opset 20) | Ultralytics-derived architecture, weights trained in the reference project | AGPL-3.0 |
| `orientation_4class.onnx` | 4-class image orientation classifier (0/90/180/270) | Trained in the reference project | Project-internal; no separate license file was shipped with the reference assets |
| `slot_digit_cnn.onnx` | Per-wheel slot CNN (`state`/`digit`/`pair` heads) | Trained in the reference project | Project-internal; no separate license file was shipped with the reference assets |
| `ppocr_v5_det_mobile.onnx` | PP-OCRv5 mobile text detector | PaddleOCR, ONNX conversion via RapidOCR | Apache-2.0 |
| `ppocr_v5_en_rec_mobile.onnx` | PP-OCRv5 English mobile recognizer | PaddleOCR, ONNX conversion via RapidOCR | Apache-2.0 |
| `ppocr_cls_mobile.onnx` | PP-OCR text-line orientation classifier (48×192, labels `0`/`180`) | PaddleOCR, ONNX conversion via RapidOCR | Apache-2.0 |

Sizes and SHA-256 hashes of the exact bundled bytes are recorded in
`python_app/assets/engine/v1/manifest.json`.

## Runtime components (bundled/installed into the APK)

| Component | Version | License |
|---|---|---|
| Serious Python (`serious_python` / `serious_python_android`) | 6.2.0 | Apache-2.0 |
| CPython (Android runtime) | 3.12.x | PSF-2.0 |
| ONNX Runtime (Android wheel, Flet index) | 1.32.0 | MIT |
| OpenCV Python headless (Android wheel, Flet index) | 5.0.0.93 | Apache-2.0 |
| NumPy (Android wheel, Flet index) | 2.5.4 | BSD-3-Clause |
| Pillow (Android wheel, Flet index) | 13.0.0 | MIT-CMU |
| PyYAML (Android wheel, Flet index) | 6.0.3 | MIT |
| RapidOCR (Python wheel; used by the reference engine's `gas_engine/ocr.py`) | 3.10.1 | Apache-2.0 |
| RapidOCR dependencies (pyclipper, Shapely, OmegaConf, tqdm, requests + urllib3/certifi/idna/charset-normalizer, colorlog, six, protobuf, flatbuffers, packaging; Flet Android wheels for libjpeg/webp/tiff/freetype/yaml/geos/cpp-shared) | pinned in `python_app/requirements.txt` | MIT / BSD / Apache-2.0 / MPL-2.0 / LGPL (see wheel metadata) |
| Flutter SDK / embedding | 3.47.7 | BSD-3-Clause |
| `image_picker` (Flutter plugin) | 1.2.x | BSD-3-Clause |

## Build/test tooling (not distributed in the APK)

| Component | Version | License |
|---|---|---|
| Android Gradle Plugin | 9.1.0 | Apache-2.0 |
| Gradle | 9.3.1 | Apache-2.0 |
| Kotlin Gradle plugin (only used by third-party Flutter plugin modules) | 2.4.0 | Apache-2.0 |
| GitHub Actions (`actions/checkout`, `actions/setup-java`, `actions/cache`, `actions/upload-artifact`, `actions/download-artifact`, `subosito/flutter-action`, `softprops/action-gh-release`) | — | MIT / respective repository licenses |
