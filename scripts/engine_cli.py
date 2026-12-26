#!/usr/bin/env python3
"""Command-line interface for the standalone gas-meter OCR engine.

Examples:
    .venv/bin/python scripts/engine_cli.py example/20261208_151536.jpg
    .venv/bin/python scripts/engine_cli.py --jsonl --output out.jsonl example/
    .venv/bin/python scripts/engine_cli.py --pretty img1.jpg img2.jpg
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gas_engine import MeterEngine  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def expand_inputs(inputs: list[str]) -> list[Path]:
    out: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            out.extend(sorted(x for x in p.iterdir() if x.is_file() and x.suffix.lower() in IMG_EXTS))
        elif any(ch in item for ch in "*?["):
            out.extend(sorted(Path(x) for x in glob.glob(item) if Path(x).is_file()))
        else:
            out.append(p)
    # De-duplicate while preserving order.
    seen: set[str] = set()
    uniq: list[Path] = []
    for p in out:
        key = str(p)
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    return uniq


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone gas-meter OCR engine (ONNX reference implementation)")
    ap.add_argument("inputs", nargs="+", help="image files, directories or glob patterns")
    ap.add_argument("--config", default=None, help="engine YAML (default: configs/engine.yaml)")
    ap.add_argument("--output", default=None, help="write JSON/JSONL to this file instead of stdout")
    ap.add_argument("--jsonl", action="store_true", help="one JSON object per line (batch mode)")
    ap.add_argument("--pretty", action="store_true", help="indent JSON output")
    ap.add_argument("--debug-dir", default=None, help="dump annotated image/crops for each input")
    ap.add_argument("--quiet", action="store_true", help="suppress progress lines on stderr")
    args = ap.parse_args()

    files = expand_inputs(args.inputs)
    if not files:
        print("no input images found", file=sys.stderr)
        return 2

    engine = MeterEngine(args.config)
    results: list[dict] = []
    any_error = False
    for path in files:
        try:
            res = engine.analyze_path(path, debug_dir=args.debug_dir)
        except Exception as e:  # noqa: BLE001 - CLI reports per-file failure
            any_error = True
            res = {"schema_version": "1.0", "status": "error", "source": str(path), "error": f"{type(e).__name__}: {e}"}
        results.append(res)
        if not args.quiet and len(files) > 1:
            d = res.get("display", {})
            s = res.get("serial", {})
            print(
                f"[{path.name}] status={res.get('status')} display={d.get('value_str') or d.get('digits', '')!r} "
                f"serial={s.get('text', '')!r} total={res.get('timings_ms', {}).get('total', '?')}ms",
                file=sys.stderr,
            )

    # Single-input invocation returns a bare result object; batch returns a list.
    payload: object = results[0] if len(files) == 1 else results
    if args.jsonl:
        text = "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n"
    else:
        text = json.dumps(payload, ensure_ascii=False, indent=2 if args.pretty else None) + "\n"
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 1 if any_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
