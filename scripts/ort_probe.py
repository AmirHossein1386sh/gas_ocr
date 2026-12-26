#!/usr/bin/env python3
"""Run one ONNX model in the engine venv's ONNX Runtime (helper for parity checks).

Used by scripts/check_onnx_parity.py because the system Python (with PyTorch)
has a broken onnxruntime build. Input/output are single-input/single-output
``.npz`` files holding one array under the key ``x`` / ``y``.

    .venv/bin/python scripts/ort_probe.py --model m.onnx --input x.npz --output y.npz
"""

from __future__ import annotations

import argparse

import numpy as np
import onnxruntime as ort


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(args.threads)
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(args.model, sess_options=so, providers=["CPUExecutionProvider"])
    x = np.load(args.input)["x"]
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    outs = sess.run(out_names, {in_name: x})
    if len(outs) == 1:
        np.savez(args.output, y=outs[0])
    else:
        np.savez(args.output, **{f"y{i}": o for i, o in enumerate(outs)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
