# gas_ocr_android

Flutter test app that runs the gas-meter OCR pipeline **entirely on-device** with a native
Kotlin engine (ONNX Runtime Android + OpenCV Android) and shows its JSON output. Camera
and gallery are opened with `image_picker`.

## How it works

```
Flutter UI (lib/)
  │  camera / gallery via image_picker → image bytes
  ▼
MethodChannel `gas_ocr/engine` (start / status / analyze)
  │  MainActivity → EngineBridge.kt → NativeEngine.kt (single worker thread)
  ▼
Kotlin engine (android/app/src/main/kotlin/com/gasocr/android/engine/)
  │  ONNX Runtime Android: 4 fixed models, max 4 sessions
  │  OpenCV Android: preprocessing, crops, quality metrics
  ▼
analysis JSON (schema_version "1.0")
```

- `Pipeline.kt` is a production-path port of the reference Python pipeline: 4-class
  orientation (fast path, TTA, all-rotation evidence cues), detector with adaptive rescue
  plus low-threshold zoomed rescue for small/atypical barcode lines, mechanical wheel-slot
  reader (slot CNN + PP-OCR verifier + component-centred fallback for tilted/covered wheel
  rows), rec-only display line fallback, and serial line reader with confidence-gated zoom
  rescue. Ablation/legacy paths (det+rec fallback, fixed ops/variants, line orientation
  classifier, debug dumps) were intentionally dropped.
- Exactly 4 ONNX models are bundled under `android/app/src/main/assets/engine/v1/`
  (total ~24.0 MB):
  - `detector_v3_960.onnx` — gas-meter display/serial detector
  - `orientation_4class.onnx` — image orientation classifier (0/90/180/270)
  - `slot_digit_cnn.onnx` — mechanical wheel-slot CNN
  - `ppocr_v5_en_rec_mobile.onnx` — PP-OCRv5 English recogniser
- Runtime config `engine_config.json`, recogniser dictionary `rec_chars.json` and asset
  manifest `manifest.json` sit next to the models. On first launch the models are copied from
  assets into app files storage (`filesDir/engine/v1`), OpenCV is initialised, ONNX Runtime
  sessions are created and warmed up on a background thread before the UI reports
  «موتور آماده».
- There is no Python runtime, no embedded interpreter, no RapidOCR and no loopback HTTP
  server in the app. The app does not request the `INTERNET` permission.

## Project layout

```
lib/
  main.dart
  models/analysis_result.dart    # typed view over the engine JSON
  services/engine_service.dart   # MethodChannel client for the native engine
  pages/home_page.dart           # camera/gallery buttons, preview, states
  widgets/result_card.dart       # key result fields + full JSON output
android/app/src/main/
  assets/engine/v1/              # 4 ONNX models + engine_config.json + rec_chars.json + manifest.json
  java/com/gasocr/android/MainActivity.java
  kotlin/com/gasocr/android/
    bridge/EngineBridge.kt       # MethodChannel `gas_ocr/engine`
    bridge/NativeEngine.kt       # asset staging, sessions, warm-up, analyze queue
    engine/                      # Kotlin port of the OCR pipeline
  AndroidManifest.xml
test/                            # Dart model + widget tests
.github/workflows/android.yml    # CI: analyze, test, build APKs, publish Release
docs/THIRD_PARTY.md              # component and model licensing
```

## Local build

Requirements: Flutter 3.47.7, JDK 17+, Android SDK with platforms 35 and 36, build-tools
36.0.0. Only 64-bit ABIs are built (`arm64-v8a`, `x86_64`); 32-bit native libraries shipped
inside the ONNX Runtime and OpenCV AARs are excluded from packaging.

```bash
flutter pub get
flutter analyze
flutter test

# Universal APK (arm64 + x86_64)
flutter build apk --release --target-platform android-arm64,android-x64
# or per ABI:
flutter build apk --release --split-per-abi --target-platform android-arm64,android-x64
```

Outputs: `build/app/outputs/flutter-apk/app-release.apk` (universal arm64 + x86_64,
~103 MB) and `app-arm64-v8a-release.apk` (~56 MB), `app-x86_64-release.apk` (~72 MB) with
`--split-per-abi`. Native libraries are compressed in the APK
(`useLegacyPackaging = true`) and extracted by Android at install time. The release APK has
no network permissions and bundles no Python runtime, wheels or site-packages.

## CI and Releases (GitHub Actions)

`.github/workflows/android.yml` runs on every push/PR and on `workflow_dispatch`:

1. `flutter pub get`, `flutter analyze`, `flutter test`
2. Builds three release APKs and uploads them as the workflow artifact
   `gas-ocr-android-apk`:
   - `gas-ocr-android-<version>-universal.apk` (arm64 + x86_64)
   - `gas-ocr-android-<version>-arm64-v8a.apk`
   - `gas-ocr-android-<version>-x86_64.apk`
3. **Release**:
   - every push to `main` (and manual runs without `release_tag`) publishes a pre-release
     `v<version>-build.<run_number>` with all three APKs;
   - pushing a `v*` tag (for example `git tag v1.0.0 && git push origin v1.0.0`) or
     running the workflow manually with `release_tag=v1.0.0` publishes a stable release.

Release APKs use the debug signing key on purpose, so they are installable for testing
without repository secrets.

## E2E test on a device

```bash
adb install -r build/app/outputs/flutter-apk/app-arm64-v8a-release.apk
adb push ../gas_ocr/example/20261208_151536.jpg /sdcard/Pictures/
```

Open **Gas OCR Lab**, wait for «موتور آماده» (the first launch copies the 4 models once),
then tap «گالری» (pick the pushed image) or «دوربین». The app shows the preview, key
engine fields (display value, serial, confidences, method, warnings, timing) and the full
JSON. Reference result for `example/20261208_151536.jpg`:
`display=00041.838`, `digits=00041838`, `serial=20240404195529`,
`method=mechanical_slots`, `action=accept`.

## Licensing

- `detector_v3_960.onnx` is derived from the Ultralytics YOLO architecture and is
  distributed under **AGPL-3.0**; redistribution of APKs containing this model must comply
  with AGPL-3.0 obligations.
- `ppocr_v5_en_rec_mobile.onnx` comes from PaddleOCR (ONNX conversion via RapidOCR) and is
  **Apache-2.0**.
- `orientation_4class.onnx` and `slot_digit_cnn.onnx` were trained in the reference
  project (no separate license file was shipped with the reference assets).
- Runtime components: ONNX Runtime Android 1.32.0 (MIT), OpenCV Android 4.9.0
  (Apache-2.0), Flutter (BSD-3-Clause), `image_picker` (BSD-3-Clause).
- See `docs/THIRD_PARTY.md` for the full component/license table.
