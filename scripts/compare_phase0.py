#!/usr/bin/env python3
"""Phase-0 report: compare models on the clean source-A test subset (19 images)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MODELS = [
    ("baseline_640", "baseline 640 (A+B noisy)"),
    ("imgsz960", "imgsz 960 (A+B noisy)"),
    ("A_only_960", "A-only 960 (clean teacher)"),
]


def main() -> None:
    data = {}
    for key, label in MODELS:
        m = json.loads((REPORTS / key / "metrics.json").read_text())
        data[key] = m["per_source"]["A"]

    keys = ["map50", "map50_95", "precision", "recall"]
    names = ["mAP50", "mAP50-95", "Precision", "Recall"]
    colors = ["#7f8c9a", "#e67e22", "#2ecc71"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    x = np.arange(len(keys))
    w = 0.26
    ax = axes[0]
    for i, (key, label) in enumerate(MODELS):
        vals = [data[key][k] for k in keys]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=label, color=colors[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 1.08)
    ax.set_title("A-test overall (19 images, clean manual labels)")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    x = np.arange(2)
    for i, (key, label) in enumerate(MODELS):
        pc = data[key]["per_class"]
        vals = [pc["display"]["ap50"], pc["serial"]["ap50"]]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=label, color=colors[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(["display AP50", "serial AP50"]); ax.set_ylim(0, 1.08)
    ax.set_title("A-test per class")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Phase 0: effect of noisy source-B labels vs clean A-only training", fontsize=13)
    fig.tight_layout()
    out = REPORTS / "charts" / "phase0_A_only_vs_baseline.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("chart ->", out)

    lines = [
        "# Phase 0 - A-only teacher vs A+B noisy models",
        "",
        "Evaluated on the clean source-A test subset (19 images, manual tight labels).",
        "Source-B labels are noisy Roboflow-Instant boxes, so the full 40-image test mAP is not comparable across models.",
        "",
        "| model | mAP50 | mAP50-95 | Precision | Recall | display AP50 | serial AP50 | serial P | serial R |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key, label in MODELS:
        a = data[key]
        lines.append(
            f"| {label} | {a['map50']:.4f} | {a['map50_95']:.4f} | {a['precision']:.4f} | {a['recall']:.4f} | "
            f"{a['per_class']['display']['ap50']:.4f} | {a['per_class']['serial']['ap50']:.4f} | "
            f"{a['per_class']['serial']['precision']:.4f} | {a['per_class']['serial']['recall']:.4f} |"
        )
    lines += [
        "",
        "Findings:",
        "- Noisy B labels hurt precision on A-test: imgsz960 (A+B) serial precision 0.675 vs A-only 0.915.",
        "- A-only teacher reaches the best mAP50-95 (0.4486) and precision (0.9563) on A-test.",
        "- A-test has only 19 images, so serial AP50 is noisy (baseline 640 gets 0.698 here).",
        "- The teacher pre-labels B with tight boxes (display median area 2.3% vs old 24.8%; serial 0.8% vs old 21.3%).",
        "- Next: human review of B pre-labels, then train on A + corrected B and evaluate on clean labels.",
        "",
        "Charts: `charts/phase0_A_only_vs_baseline.png`.",
        "Per-model metrics: `A_only_960/metrics.json`; chart copy: `A_only_960/charts/phase0_A_only_vs_baseline.png`.",
    ]
    (REPORTS / "phase0_A_only.md").write_text("\n".join(lines) + "\n")
    print("summary ->", REPORTS / "phase0_A_only.md")


if __name__ == "__main__":
    main()
