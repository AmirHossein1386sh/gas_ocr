#!/usr/bin/env bash
# Local Linux-desktop E2E helper for the isolated Flutter test app.
#
# Usage:
#   tool/e2e_linux.sh harness <image-dir> [out.json] [filter]   # batch OCR (e2e_harness.dart)
#   tool/e2e_linux.sh ui <image-file> [seconds]                 # real app UI path (main.dart)
#   tool/e2e_linux.sh full                                      # manual-12 from ../example + Python check
#
# Requires a running X/Wayland display (or set DISPLAY, e.g. DISPLAY=:0).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FLUTTER="${FLUTTER_BIN:-/home/amir-pc/development/flutter/bin/flutter}"
# flutter_onnxruntime needs a display even for the headless harness target.
DISPLAY="${DISPLAY:-:0}"
export DISPLAY

mode="${1:-full}"
cd "$ROOT"

case "$mode" in
  full)
    dir="${2:-/home/amir-pc/lab/gas_ocr/example}"
    out="${3:-/tmp/opencode/dart_v3_results.json}"
    # Default filter = the 12-image manual-12 evaluation set; override with E2E_ONLY.
    filter="${E2E_ONLY:-20261214_151632,20261214_151637,20261214_151712,20261214_151719,20261214_151746,20261214_151802,20261214_151815,20261214_151831,20261215_081930,20261215_082001,20261215_081957,20261215_082005}"
    "$FLUTTER" build linux --debug -t lib/e2e_harness.dart >/dev/null
    E2E_IMAGES="$dir" E2E_OUT="$out" E2E_ONLY="$filter" \
      timeout 600 ./build/linux/x64/debug/bundle/gas_meter_ocr_e2e
    echo "Results JSON: $out"
    ;;
  harness)
    dir="${2:?usage: tool/e2e_linux.sh harness <image-dir> [out.json] [filter]}"
    out="${3:-/tmp/opencode/dart_v3_results.json}"
    filter="${4:-}"
    "$FLUTTER" build linux --debug -t lib/e2e_harness.dart >/dev/null
    E2E_IMAGES="$dir" E2E_OUT="$out" E2E_ONLY="$filter" \
      timeout 600 ./build/linux/x64/debug/bundle/gas_meter_ocr_e2e
    echo "Results JSON: $out"
    ;;
  ui)
    image="${2:?usage: tool/e2e_linux.sh ui <image-file> [seconds]}"
    secs="${3:-35}"
    "$FLUTTER" build linux --debug >/dev/null
    # The app stays open after analysis; timeout stops it after capturing markers.
    set +e
    E2E_TEST_IMAGE="$image" timeout "$secs" \
      ./build/linux/x64/debug/bundle/gas_meter_ocr_e2e 2>&1 | grep -E 'UI_OCR_(RESULT|ERROR)'
    status="${PIPESTATUS[0]}"
    set -e
    # 124 = timeout killed the still-open window, which is expected.
    if [ "$status" -ne 0 ] && [ "$status" -ne 124 ]; then exit "$status"; fi
    ;;
  *)
    echo "unknown mode: $mode (expected: full | harness | ui)" >&2
    exit 2
    ;;
esac
