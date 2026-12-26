#!/usr/bin/env python3
"""Compare baseline_640 vs imgsz960 on the test split and build the top-level report."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MODELS = ["baseline_640", "imgsz960"]
LABELS = {"baseline_640": "baseline 640", "imgsz960": "imgsz 960"}
CLASSES = ["display", "serial"]


def load(name: str) -> dict:
    return json.loads((REPORTS / name / "metrics.json").read_text())


def comparison_chart(data: dict[str, dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    keys = ["map50", "map50_95", "precision", "recall"]
    labels = ["mAP50", "mAP50-95", "Precision", "Recall"]
    x = np.arange(len(keys))
    w = 0.36
    ax = axes[0]
    for i, name in enumerate(MODELS):
        m = data[name]["heads"]["one2many"]["mAP"]
        vals = [m[k] for k in keys]
        bars = ax.bar(x + (i - 0.5) * w, vals, w, label=LABELS[name])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("score")
    ax.set_title("Test overall (one-to-many head)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    x = np.arange(len(CLASSES))
    for i, name in enumerate(MODELS):
        pc = data[name]["heads"]["one2many"]["mAP"]["per_class"]
        vals = [pc[c]["ap50"] for c in CLASSES]
        bars = ax.bar(x + (i - 0.5) * w, vals, w, label=LABELS[name])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("AP50")
    ax.set_title("Test per-class AP50 (one-to-many head)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("YOLO26n fine-tune: baseline 640 vs imgsz 960", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"chart -> {out_path}")


def write_summary(data: dict[str, dict]) -> None:
    lines = ["# YOLO26n fine-tune - gas meter regions", ""]
    lines.append("Dataset: `display` (consumption window) + `serial` (serial number).")
    lines.append("Split: train 474 / val 101 / test 40 images (sources A and B merged).")
    lines.append("")
    lines.append("## Test metrics (one-to-many head, default NMS)")
    lines.append("")
    lines.append("| model | mAP50 | mAP50-95 | Precision | Recall |")
    lines.append("|---|---|---|---|---|")
    for name in MODELS:
        m = data[name]["heads"]["one2many"]["mAP"]
        lines.append(f"| {LABELS[name]} | {m['map50']:.4f} | {m['map50_95']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} |")
    lines.append("")
    lines.append("## Test metrics (e2e / NMS-free head)")
    lines.append("")
    lines.append("| model | mAP50 | mAP50-95 | Precision | Recall |")
    lines.append("|---|---|---|---|---|")
    for name in MODELS:
        m = data[name]["heads"]["e2e"]["mAP"]
        lines.append(f"| {LABELS[name]} | {m['map50']:.4f} | {m['map50_95']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} |")
    lines.append("")
    lines.append("## Per-class AP50 / AP50-95 (one-to-many, test)")
    lines.append("")
    lines.append("| model | class | AP50 | AP50-95 | Precision | Recall |")
    lines.append("|---|---|---|---|---|---|")
    for name in MODELS:
        pc = data[name]["heads"]["one2many"]["mAP"]["per_class"]
        for c in CLASSES:
            v = pc[c]
            lines.append(f"| {LABELS[name]} | {c} | {v['ap50']:.4f} | {v['ap50_95']:.4f} | {v['precision']:.4f} | {v['recall']:.4f} |")
    lines.append("")
    lines.append("## Per-source test mAP50 (one-to-many)")
    lines.append("")
    lines.append("| model | source A | source B |")
    lines.append("|---|---|---|")
    for name in MODELS:
        ps = data[name]["per_source"]
        lines.append(f"| {LABELS[name]} | {ps['A']['map50']:.4f} | {ps['B']['map50']:.4f} |")
    lines.append("")
    lines.append("## Charts")
    lines.append("")
    for p in sorted((REPORTS / "charts").glob("*")):
        lines.append(f"- `charts/{p.name}`")
    lines.append("")
    lines.append("Per-model reports: `baseline_640/` and `imgsz960/`.")
    (REPORTS / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"summary -> {REPORTS / 'summary.md'}")


def main() -> None:
    data = {name: load(name) for name in MODELS}
    charts = REPORTS / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    comparison_chart(data, charts / "model_comparison.png")

    # Copy the best model's charts to the top-level charts folder.
    best = "imgsz960"
    for p in (REPORTS / best / "charts").glob("*"):
        if p.is_file():
            shutil.copy2(p, charts / p.name)
    write_summary(data)


if __name__ == "__main__":
    main()
