# gas_ocr_android

Simple Flutter test app that runs the **unmodified reference Python OCR engine** on Android
and shows its output. Camera and gallery are opened with `image_picker`.

## How it works

```
Flutter UI (lib/)
  │  camera / gallery via image_picker → image bytes
  ▼
Loopback HTTP (127.0.0.1:55001)
  │  python_app/main.py  (GET /health, POST /analyze)
  ▼
gas_engine.MeterEngine.analyze_bytes()  ← copied verbatim from the reference project
```

- The Python engine runs in-process through [`serious_python`](https://pub.dev/packages/serious_python)
  6.2.0 (embedded CPython 3.12 + Android wheels for `onnxruntime`, `opencv-python-headless`,
  `numpy`, `pillow`, `PyYAML` and the reference engine's `rapidocr` wrapper with its
  dependencies). `SERIOUS_PYTHON_ANDROID_EXTRACT_PACKAGES=rapidocr*` makes Gradle extract
  `rapidocr` to app files on first launch because it loads its YAML config from disk paths.
- `python_app/gas_engine/`, `python_app/configs/engine.yaml` and
  `python_app/assets/engine/v1/` are byte-identical copies of the reference project.
  Only `python_app/main.py` (HTTP bridge) and `python_app/requirements.txt` are added.
- There is **no Kotlin code** in this repository. `MainActivity` is a minimal Java class,
  and no Kotlin source directories or tests exist under `android/`. Third-party Flutter
  plugins (`image_picker`, `serious_python`) are dependencies built by Gradle.

## Project layout

```
python_app/
  main.py                        # loopback HTTP bridge around MeterEngine
  requirements.txt               # pinned Android wheel versions (Python 3.12)
  gas_engine/                    # unmodified copy of the reference engine
  configs/engine.yaml            # unmodified copy
  assets/engine/v1/*.onnx        # unmodified copy + manifest.json
lib/
  main.dart
  models/analysis_result.dart    # typed view over the engine JSON
  services/engine_service.dart   # SeriousPython.run() + HTTP client
  pages/home_page.dart           # camera/gallery buttons, preview, states
  widgets/result_card.dart       # key result fields + full JSON output
android/
  app/src/main/java/com/gasocr/android/MainActivity.java
  app/build.gradle.kts           # Java-only app; 64-bit builds, compressed native libs
test/                            # Dart model + widget tests
.github/workflows/android.yml    # CI: analyze, test, build APKs, publish Release
```

## Local build

Requirements: Flutter 3.47.7, JDK 17+, Android SDK with platforms 35 and 36 (the `jni` /
`jni_flutter` plugins compile against API 35), build-tools 36.0.0, CMake 3.22.1 and NDK
28.2.13676358 (needed by the `jni` plugin that ships with Serious Python). Only 64-bit ABIs
are supported (`arm64-v8a`, `x86_64`) because the `onnxruntime` Android wheels do not exist
for 32-bit ABIs.

```bash
export SERIOUS_PYTHON_VERSION=3.12
export SERIOUS_PYTHON_APP="$PWD/build/python-app"
export SERIOUS_PYTHON_SITE_PACKAGES="$PWD/build/site-packages"
export SERIOUS_PYTHON_ANDROID_EXTRACT_PACKAGES='rapidocr*'

flutter pub get
flutter analyze
flutter test

# 1) Download Android wheels and stage the Python app (same env vars must stay set)
dart run serious_python:main package python_app -p Android \
  --arch arm64-v8a --arch x86_64 \
  -r -r -r python_app/requirements.txt

# Optional (same as CI): drop rapidocr's unused ~31 MB default PP-OCRv6 models;
# gas_engine passes its own PP-OCRv5 model paths to RapidOCR.
rm -f build/site-packages/*/rapidocr/models/*.onnx

# 2) Build the APK (only the 64-bit ABIs)
flutter build apk --release --target-platform android-arm64,android-x64
# or per ABI:
flutter build apk --release --split-per-abi --target-platform android-arm64,android-x64
```

Outputs: `build/app/outputs/flutter-apk/app-release.apk` (universal, arm64 + x86_64,
~147 MB) and `app-arm64-v8a-release.apk` (~94 MB), `app-x86_64-release.apk` (~100 MB) with
`--split-per-abi`. Native libraries are compressed in the APK (`useLegacyPackaging = true`)
and extracted by Android at install time.

## CI and Releases (GitHub Actions)

`.github/workflows/android.yml` runs on every push/PR and on `workflow_dispatch`:

1. `flutter pub get`, `flutter analyze`, `flutter test`
2. `dart run serious_python:main package ...` (Android wheels, arm64-v8a + x86_64)
3. Builds three release APKs and uploads them as the workflow artifact
   `gas-ocr-android-apk`:
   - `gas-ocr-android-<version>-universal.apk` (arm64 + x86_64)
   - `gas-ocr-android-<version>-arm64-v8a.apk`
   - `gas-ocr-android-<version>-x86_64.apk`
4. **Release**:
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

Open **Gas OCR Lab**, wait for «موتور آماده» (first launch unpacks the Python app once),
then tap «گالری» (pick the pushed image) or «دوربین». The app shows the preview, key
engine fields (display value, serial, confidences, method, warnings, timing) and the full
JSON. Reference result for `example/20261208_151536.jpg`:
`display=00041.838`, `digits=00041838`, `serial=20240404195529`,
`method=mechanical_slots`, `action=accept`.

## Notes

- First launch takes a few seconds to unpack `app.zip` (~29 MB, mostly the ONNX models)
  and `extract.zip` (`rapidocr`, ~1.5 MB after dropping its unused default models) into
  the app files directory. The APK is still large (universal ~147 MB, arm64 ~94 MB,
  x86_64 ~100 MB) because it bundles the embedded Python runtime and compiled Android
  wheels (`onnxruntime`, `opencv-python-headless`, `numpy`, ...). Use the per-ABI APKs
  for device testing (`arm64-v8a` for most phones).
- The app needs the `INTERNET` permission only for the loopback bridge to the embedded
  Python process; it makes no external network calls.
- Model licensing notes are in `docs/THIRD_PARTY.md`.
