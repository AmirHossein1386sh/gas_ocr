# gas_meter_ocr_e2e — standalone on-device OCR test app

An **isolated Flutter test app** that transfers the Android gas-meter OCR
requirements into a single app and runs the whole Phase-3 "OCR-first" pipeline
**locally on the device in pure Dart**. It captures or picks a meter photo, runs
PP-OCRv6_small exported to ONNX through `flutter_onnxruntime`, and displays the
meter reading and serial number in the original image frame.

Nothing outside this directory was modified. No reference model, data, legacy
module, or Python pipeline is used at runtime, and ground truth is never read by
the app.

## What the app does

1. **Take photo** (rear camera) or **Choose from gallery** via `image_picker`.
2. **Preview** the image immediately, then show an on-device OCR loading state.
3. **Analyze locally** with the Dart port of `ocr_first` Phase-3 v3:
   - quality assessment + enhancement plan (identity / denoise / contrast / etc.)
   - 0° / 180° strip localization (`StripLocalizer`, red-band + dark-counter bands)
   - minimal crop-band OCR on both hypotheses and serial-free orientation scoring
   - full-image OCR readability fallback when crop evidence is weak/tied
   - full band-crop recovery (multi preprocessing × height variants, normalization,
     combined split, boundary recovery, reading policy V3, serial policy V3)
   - assembly + validation of the public `gas-meter-ocr-3.0` response
4. **Results UI**
   - overall status (`SUCCESS` / `PARTIAL` / `NO_RESULT` / `INVALID_IMAGE`)
   - Meter reading card: value, status (`DETECTED` / `UNCERTAIN` / `NOT_FOUND`),
     integer / fractional parts, confidence bar
   - Serial number card: value, status, confidence bar
   - bounding-box overlay on the preview, mapped in `ORIGINAL_FRAME` coordinates
   - expandable details: orientation (0°/180°), orientation confidence, quality
     warnings, schema version, model/config version, on-device timing, signals
   - accessible labels (`Semantics` live regions, labelled result cards)
   - error banner for decode / runtime / file errors; retry action
5. **Never fabricates values**: `UNCERTAIN` / `NOT_FOUND` cards show a status and
   hint, with `value: null` and no overlay box.

Config version: `ocr-first-phase3-2026-12-23.2` · Model: `PP-OCRv6_small`.

## Layout

```
gas_meter_ocr_e2e/
├── lib/
│   ├── main.dart                 # Flutter app + UI + box overlay painter
│   ├── e2e_harness.dart          # headless batch runner (real ONNX OCR)
│   ├── ocr_first_adapter.dart    # reference public-response parser/validator (copied unchanged)
│   └── ocr/
│       ├── config.dart           # Phase-3 v3 config (thresholds, plans, policies)
│       ├── common.dart           # numeric / map / box helpers
│       ├── image_utils.dart      # decode, resize (bilinear/bicubic), rotate, crop, morphology, CLAHE…
│       ├── ppocr.dart            # PP-OCRv6 ONNX det + rec engine
│       ├── quality.dart          # image quality metrics + enhancement plan/application
│       ├── strip_localizer.dart  # 0/180 strip localizer (red/dark counter bands)
│       ├── text_candidates.dart  # normalization, grouping, classification, V1 resolvers
│       ├── recovery.dart         # crop recovery, reading V3 + serial V3 resolvers
│       ├── orientation.dart      # orientation scoring / selection (serial-free)
│       └── pipeline.dart         # v3 orchestration + public response builder/validator
├── assets/models/                # PP-OCRv6_small det/rec ONNX + 18710-entry CTC dict
├── test/
│   ├── widget_test.dart          # UI flows, states, accessibility, schema guards
│   └── ocr_units_test.dart       # normalization, splits, serial/orientation policy, contract
├── tool/e2e_linux.sh             # Linux desktop E2E helper (harness / UI / manual-12)
├── android/                      # generated Android scaffold (build not verified here)
└── linux/                        # generated Linux desktop scaffold (used for local verification)
```

Model assets are bundled under `assets/models/`:
`ppocrv6_small_det.onnx` (~9.9 MB), `ppocrv6_small_rec.onnx` (~21.2 MB),
`ppocrv6_small_rec_chars.json` (18,710 entries).

## Public contract (`gas-meter-ocr-3.0`)

Unchanged. Every result is built and validated in pure Dart
(`buildPublicResponse` + `validatePublicResponseMap`, and re-parsed with
`OcrFirstResponse.parse` from the reference adapter):

- top-level keys: `schemaVersion`, `coordinateSpace` (`ORIGINAL_FRAME`),
  `status`, `orientation {rotation, confidence}`, `quality {status, warnings}`,
  `meterReading {status, value, integerPart, fractionalPart, boundingBox, confidence}`,
  `serialNumber {status, value, boundingBox, confidence}`
- overall status: reading `DETECTED` → `SUCCESS`; reading `UNCERTAIN` or serial
  `DETECTED` → `PARTIAL`; else `NO_RESULT`; quality `INVALID_IMAGE` → `INVALID_IMAGE`
- no internal / diagnostic keys leak into the public payload; runtime
  diagnostics live only in `PipelineResult` for the UI.

## Run tests and analyzer

```bash
export PATH="/home/amir-pc/development/flutter/bin:$PATH"
cd /home/amir-pc/lab/gas_ocr/gas_meter_ocr_e2e

flutter pub get
flutter analyze          # clean
flutter test             # 30 tests: 11 widget/app tests + 19 unit/contract tests
flutter build linux --debug
```

## Run the app on Linux desktop (verified locally)

The desktop environment has a display at `DISPLAY=:0`:

```bash
DISPLAY=:0 ./build/linux/x64/debug/bundle/gas_meter_ocr_e2e
```

Use **Take photo** / **Choose from gallery** in the window. For a headless /
scripted check, inject one image through an environment variable (only read at
startup; prints a single `UI_OCR_RESULT …` marker on stdout):

```bash
DISPLAY=:0 E2E_TEST_IMAGE=/home/amir-pc/lab/gas_ocr/example/20261214_151637.jpg \
  ./build/linux/x64/debug/bundle/gas_meter_ocr_e2e
# UI_OCR_RESULT name=20261214_151637.jpg status=SUCCESS rot=180
#   reading=DETECTED:00001.083 serial=DETECTED:20211003750297 quality=DEGRADED ms=4854.86
```

`tool/e2e_linux.sh` wraps these flows:

```bash
tool/e2e_linux.sh ui /home/amir-pc/lab/gas_ocr/example/20261214_151637.jpg
tool/e2e_linux.sh full                 # manual-12 batch -> /tmp/opencode/dart_v3_results.json
tool/e2e_linux.sh harness <dir> <out.json> [comma-separated name filter]
```

## Linux real-OCR E2E results (manual-12)

Run with the real ONNX models on the Linux desktop build; orientation is
serial-free, 0°/180° only, no training performed.
Compared against the reference Python Phase-3 v3 run
(`/tmp/opencode/py_v3_summary.json`; the reference project itself was not
modified).

| image | rotation py/dart | reading py | reading dart | serial py | serial dart | quality |
|---|---|---|---|---|---|---|
| 20261214_151632.jpg | 0 / 0 | DETECTED `01000.001` | DETECTED `01000.001` | DETECTED `20210603597376` | DETECTED `20210603597376` | ACCEPTABLE |
| 20261214_151637.jpg | 180 / 180 | DETECTED `00001.083` | DETECTED `00001.083` | DETECTED `20211003750297` | DETECTED `20211003750297` | DEGRADED (`soft`) |
| 20261214_151712.jpg | 180 / 180 | DETECTED `00180.962` | DETECTED `00180.962` | DETECTED `20250904365921` | DETECTED `20250904365921` | ACCEPTABLE |
| 20261214_151719.jpg | 180 / 180 | DETECTED `00001.490` | DETECTED `00001.490` | DETECTED `20211003750099` | DETECTED `20211003750099` | DEGRADED (`soft`) |
| 20261214_151746.jpg | 180 / 180 | DETECTED `01010.001` | DETECTED `01010.001` | DETECTED `20220103818403` | DETECTED `20220103818403` | ACCEPTABLE |
| 20261214_151802.jpg | 180 / 180 | NOT_FOUND | NOT_FOUND | DETECTED `20230403921197` | DETECTED `20230403921197` | ACCEPTABLE |
| 20261214_151815.jpg | 0 / 0 | DETECTED `02735.276` | DETECTED `02735.276` | DETECTED `20230403901366` | DETECTED `20230403901366` | DEGRADED (`soft`) |
| 20261214_151831.jpg | 0 / 0 | UNCERTAIN | UNCERTAIN | DETECTED `20240404182168` | DETECTED `20240404182168` | ACCEPTABLE |
| 20261215_081930.jpg | 0 / 0 | DETECTED `00000.601` | UNCERTAIN | NOT_FOUND | NOT_FOUND | DEGRADED (`soft`) |
| 20261215_082001.jpg | 0 / 0 | DETECTED `00000.296` | DETECTED `00000.296` | UNCERTAIN | UNCERTAIN | ACCEPTABLE |
| 20261215_081957.jpg | 0 / 0 | NOT_FOUND | NOT_FOUND | UNCERTAIN | UNCERTAIN | ACCEPTABLE |
| 20261215_082005.jpg | 0 / 0 | DETECTED `00000.597` | DETECTED `00000.297` | UNCERTAIN | UNCERTAIN | ACCEPTABLE |

Summary: **12/12** orientation, **12/12** serial status/value, **12/12** quality
status/warnings, **10/12** reading status/value, **10/12** overall status
matched the Python pipeline exactly. Wall time per image on the debug Linux
build was ~2.5–4.4 s (model load ~0.16 s once).

### Known divergences (honest report)

- `20261215_081930`: Dart reads the combined band as `0000060-` (7 digits),
  producing `NON_STANDARD_DIGIT_LAYOUT` → reading `UNCERTAIN` (`PARTIAL`);
  Python reads `00000601` → `00000.601` (`SUCCESS`).
- `20261215_082005`: both detect `00000.x97`, Dart returns `00000.297`
  (`00000.297`/`00000.597` are both valid candidates; crop preprocessing /
  fuzzy crop boundaries differ slightly, and ONNX Runtime numerics differ
  between Python and the embedded build).
- These two are borderline, low-contrast frames; all clear frames match
  exactly on both values. No values are patched or hard-coded.
- Manual ground truth quirks remain unchanged from the reference Phase 3:
  `151637` OCR is `00001.083` vs manual value `082`; `151831`/`081957` readings
  are unreadable/UNCERTAIN; serial is weak/missing on some images. The app
  reports `UNCERTAIN`/`NOT_FOUND` rather than fabricating values. Serial ground
  truth is absent in the reference effort.
- Manual-12 is evaluation-only; its label/values are not embedded in runtime
  code or assets.

## Android build / run

The Android scaffold (`android/`) is generated and the app is architected for
Android (`image_picker` camera/gallery, `flutter_onnxruntime` Android support,
bundled ONNX assets, `CAMERA` permission is not declared, so `image_picker`
uses the system camera intent). **The Android APK could not be built or run in
this environment**: there is no Android SDK/NDK (`ANDROID_HOME`/`sdkmanager`
missing), no `gradle` on `PATH`, and no emulator/device.

On a machine with the Android toolchain:

```bash
cd /home/amir-pc/lab/gas_ocr/gas_meter_ocr_e2e
flutter doctor -v
flutter pub get
flutter build apk --debug            # or: flutter build apk --release
# artifacts: build/app/outputs/flutter-apk/app-debug.apk (or app-release.apk)

# device / emulator:
flutter devices
adb install -r build/app/outputs/flutter-apk/app-debug.apk
# or directly:
flutter run -d <android-device-id>
```

## GitHub Actions → GitHub Releases (Android APK)

Workflow: `.github/workflows/android-release.yml` (`Android Release`).
It builds a **release APK on `ubuntu-latest`** with JDK 17, Android SDK,
Flutter `3.47.7`, runs `flutter analyze` + `flutter test`, then attaches the APK
and its `.sha256` to a **GitHub Release**. The app unit/widget tests use fake
OCR runners and need no display or native ONNX library, so they run in CI.

What triggers a build + release:

| Trigger | Release tag | Kind |
|---|---|---|
| Push to `main` / `master` | `v<version>-build.<run_number>` (e.g. `v0.1.0-build.12`) | Pre-release (rolling build) |
| Push tag `vX.Y.Z` (e.g. `v0.1.0`) | that tag | Full release |
| Push tag `vX.Y.Z-rc.1` | that tag | Pre-release |
| Actions → **Android Release** → *Run workflow* | optional input tag (empty = auto build tag) | Input tag, or pre-release if auto |

The APK's Android `versionName` is derived from the tag (e.g. tag `v0.2.0` →
`versionName 0.2.0`); `versionCode` uses the workflow run number. Release
assets: `gas-meter-ocr-e2e-<tag>-android.apk` (universal release APK, signed
with the Flutter debug keystore so it can be sideloaded) and
`gas-meter-ocr-e2e-<tag>-android.apk.sha256`.

Android project settings added for this build:

- `android/app/proguard-rules.pro` with `-keep class ai.onnxruntime.** { *; }`
  (required by `flutter_onnxruntime`) and wired into the release `buildTypes`.
- `android/gradle.properties` JVM heap lowered to 4 GB for hosted runners.
- `/dist/` ignored in `.gitignore` (CI staging only).

### Push this project to GitHub

`gas_meter_ocr_e2e/` is not a git repository yet. Treat it as the repository
root (it already has `.gitignore`):

```bash
cd /home/amir-pc/lab/gas_ocr/gas_meter_ocr_e2e
git init -b main
git add .
git commit -m "Gas meter OCR Flutter E2E app"
gh repo create gas-meter-ocr-e2e --private --source=. --remote=origin --push
# or: git remote add origin git@github.com:<you>/<repo>.git && git push -u origin main
```

After pushing `main`, the first pre-release build starts automatically. For a
proper versioned release:

```bash
git tag v0.1.0
git push origin v0.1.0
```

Or run the workflow manually from the GitHub **Actions** tab (`Run workflow`).

Required repo setting: workflow-level `permissions: contents: write` is
declared in the YAML, so the built-in `GITHUB_TOKEN` can create releases. If
your organization overrides this, enable **Settings → Actions → General →
Workflow permissions → Read and write permissions**.

> If you instead push the parent `lab/gas_ocr` folder as one repository, move
> `.github/workflows/android-release.yml` to the parent repo root and add
> `working-directory: gas_meter_ocr_e2e` (or `defaults.run.working-directory`)
> to the run steps.

**Verification status:** the workflow file was syntax-checked and its
tag/version bash logic was executed locally for all trigger cases, but the
workflow itself has not run on GitHub yet, and the Android build is still
unverified (no Android SDK/NDK locally). The first CI run is the real test; the
most likely failure points are AGP/Kotlin resolution with the
`flutter_onnxruntime` plugin or Android SDK package auto-install. If it fails,
check the `Install Flutter dependencies` / `Build release APK` logs; the
`proguard-rules.pro` and JDK 17 / SDK setup above cover the known plugin
requirements.

If the build fails resolving the ONNX Runtime Android AAR, follow the
`flutter_onnxruntime` package README (it may require Android `minSdk ≥ 24`
and/or the `onnxruntime-android` Maven dependency); adjust
`android/app/build.gradle.kts` in this isolated project only. No such change
was made or validated here.

## Limitations / open product items

- Pure-Dart pipeline is a faithful port of the Phase-3 v3 logic but uses
  axis-aligned detector/contour geometry instead of OpenCV contour polygons, so
  minor crop-geometry differences (and the two reading divergences above) exist.
- Only 0° / 180° orientation and the standard 5-digit integer + 3-digit decimal
  counter layout are supported; other layouts/orientations return
  `UNCERTAIN`/`NOT_FOUND` honestly.
- Phase-3 open items unchanged: 108 pending reading manual labels, 120/50
  pending serial labels, no locked Test GT, localizer recall and 90°/non-5+3
  layouts are product decisions. No training was performed.
- Android runtime behavior (camera permission prompts, gallery picker
  behavior, ONNX Runtime mobile performance, memory) remains unverified until
  an APK can be built/run on a device.
