# Third-party components and licenses

This repository bundles the following third-party binaries/assets. Verify license texts
against the original distributions before any redistribution.

> **AGPL-3.0 notice:** `detector_v3_960.onnx` is derived from the Ultralytics YOLO
> architecture/weights and is distributed under **AGPL-3.0**. Any redistribution of APKs
> containing this model must satisfy the AGPL-3.0 source-availability and notice
> obligations.

## Bundled models (`android/app/src/main/assets/engine/v1/`)

| Asset | Role | Source | License |
|---|---|---|---|
| `detector_v3_960.onnx` | Gas-meter display/serial detector (YOLO one-to-many head, opset 20) | Ultralytics-derived architecture, weights trained in the reference project | **AGPL-3.0** |
| `orientation_4class.onnx` | 4-class image orientation classifier (0/90/180/270) | Trained in the reference project | Project-internal; no separate license file was shipped with the reference assets |
| `slot_digit_cnn.onnx` | Per-wheel slot CNN (`state`/`digit`/`pair` heads) | Trained in the reference project | Project-internal; no separate license file was shipped with the reference assets |
| `ppocr_v5_en_rec_mobile.onnx` | PP-OCRv5 English mobile recognizer | PaddleOCR, ONNX conversion via RapidOCR | Apache-2.0 |

Total model payload: 23,962,033 bytes (~24.0 MB). Sizes and SHA-256 hashes of the exact
bundled bytes are recorded in `android/app/src/main/assets/engine/v1/manifest.json`.
The previously bundled `ppocr_v5_det_mobile.onnx` and `ppocr_cls_mobile.onnx` were removed
from the native 4-model app.

## Runtime components (bundled in the APK)

| Component | Version | License |
|---|---|---|
| ONNX Runtime Android (`com.microsoft.onnxruntime:onnxruntime-android`) | 1.32.0 | MIT |
| OpenCV Android (`org.opencv:opencv`) | 4.9.0 (host parity harness: OpenPnp OpenCV 4.9.0) | Apache-2.0 |
| Flutter SDK / embedding | 3.47.7 | BSD-3-Clause |
| `image_picker` (Flutter plugin) | 1.2.x | BSD-3-Clause |

## Build/test tooling (not distributed in the APK)

| Component | Version | License |
|---|---|---|
| Android Gradle Plugin | 9.1.0 | Apache-2.0 |
| Gradle | 9.3.1 | Apache-2.0 |
| Kotlin Gradle plugin | 2.4.0 | Apache-2.0 |
| GitHub Actions (`actions/checkout`, `actions/setup-java`, `actions/cache`, `actions/upload-artifact`, `actions/download-artifact`, `subosito/flutter-action`, `softprops/action-gh-release`) | — | MIT / respective repository licenses |
