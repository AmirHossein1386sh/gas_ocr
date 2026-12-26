#!/usr/bin/env python3
"""Build report charts and summary.md from the training run and metrics.json."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["display", "serial"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default="runs/detect/baseline_640")
    p.add_argument("--metrics", default="reports/metrics.json")
    p.add_argument("--out", default="reports")
    return p.parse_args()


def training_curves(run_dir: Path, out_path: Path) -> None:
    csv = run_dir / "results.csv"
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]

    def col(*cands):
        for c in cands:
            if c in df.columns:
                return df[c]
        return None

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    ax = axes[0, 0]
    for c, label in (("train/box_loss", "train box"), ("train/cls_loss", "train cls"), ("train/dfl_loss", "train dfl")):
        if c in df.columns:
            ax.plot(df["epoch"], df[c], label=label)
    ax.set_title("Train losses")
    ax.set_xlabel("epoch")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    for c, label in (("val/box_loss", "val box"), ("val/cls_loss", "val cls"), ("val/dfl_loss", "val dfl")):
        if c in df.columns:
            ax.plot(df["epoch"], df[c], label=label)
    ax.set_title("Validation losses")
    ax.set_xlabel("epoch")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[0, 2]
    for c, label in (
        ("metrics/precision(B)", "precision"),
        ("metrics/recall(B)", "recall"),
    ):
        if c in df.columns:
            ax.plot(df["epoch"], df[c], label=label)
    ax.set_title("Validation precision / recall")
    ax.set_xlabel("epoch")
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    for c, label in (("metrics/mAP50(B)", "mAP50"), ("metrics/mAP50-95(B)", "mAP50-95")):
        if c in df.columns:
            ax.plot(df["epoch"], df[c], label=label)
    ax.set_title("Validation mAP")
    ax.set_xlabel("epoch")
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    lr_cols = [c for c in df.columns if c.startswith("lr/")]
    for c in lr_cols[:1]:
        ax.plot(df["epoch"], df[c], label=c)
    ax.set_title("Learning rate")
    ax.set_xlabel("epoch")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1, 2]
    best_idx = df["metrics/mAP50-95(B)"].idxmax() if "metrics/mAP50-95(B)" in df.columns else df.index[-1]
    best = df.loc[best_idx]
    ax.axis("off")
    txt = (
        f"epochs run: {int(df['epoch'].max())}\n"
        f"best epoch: {int(best['epoch'])}\n"
        f"best mAP50: {best.get('metrics/mAP50(B)', float('nan')):.4f}\n"
        f"best mAP50-95: {best.get('metrics/mAP50-95(B)', float('nan')):.4f}\n"
        f"precision: {best.get('metrics/precision(B)', float('nan')):.4f}\n"
        f"recall: {best.get('metrics/recall(B)', float('nan')):.4f}"
    )
    ax.text(0.02, 0.95, txt, va="top", fontsize=13, family="monospace")
    ax.set_title("Best checkpoint (val)")

    fig.suptitle("YOLO26n fine-tune - gas meter regions (display / serial)", fontsize=15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"chart -> {out_path}")


def per_class_chart(metrics: dict, out_path: Path) -> None:
    pc = metrics["heads"]["one2many"]["mAP"]["per_class"]
    keys = ["ap50", "ap50_95", "precision", "recall"]
    labels = ["AP50", "AP50-95", "Precision", "Recall"]
    x = np.arange(len(keys))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, name in enumerate(CLASS_NAMES):
        vals = [pc[name][k] for k in keys]
        bars = ax.bar(x + (i - 0.5) * width, vals, width, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("score")
    ax.set_title("Per-class metrics on test (one-to-many head)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"chart -> {out_path}")


def head_comparison_chart(metrics: dict, out_path: Path) -> None:
    keys = ["map50", "map50_95", "precision", "recall"]
    labels = ["mAP50", "mAP50-95", "Precision", "Recall"]
    x = np.arange(len(keys))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, head in enumerate(("one2many", "e2e")):
        m = metrics["heads"][head]["mAP"]
        vals = [m[k] for k in keys]
        bars = ax.bar(x + (i - 0.5) * width, vals, width, label=head)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("score")
    ax.set_title("YOLO26 dual head comparison on test")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"chart -> {out_path}")


def per_source_chart(metrics: dict, out_path: Path) -> None:
    keys = ["map50", "map50_95", "precision", "recall"]
    labels = ["mAP50", "mAP50-95", "Precision", "Recall"]
    x = np.arange(len(keys))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, source in enumerate(("A", "B")):
        m = metrics["per_source"][source]
        vals = [m[k] for k in keys]
        bars = ax.bar(x + (i - 0.5) * width, vals, width, label=f"source {source}")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("score")
    ax.set_title("Per-source test metrics (one-to-many head)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"chart -> {out_path}")


def copy_plots(run_dir: Path, metrics: dict, charts: Path) -> None:
    # Training run plots
    for src, dst in (
        ("results.png", "training_results_ultralytics.png"),
        ("labels.jpg", "train_labels.jpg"),
        ("confusion_matrix.png", "val_confusion_matrix.png"),
        ("confusion_matrix_normalized.png", "val_confusion_matrix_normalized.png"),
    ):
        p = run_dir / src
        if p.exists():
            shutil.copy2(p, charts / dst)
    # Test evaluation plots per head
    eval_root = ROOT / "runs" / "eval"
    run_name = Path(metrics["weights"]).stem.replace("_best", "")
    for head in ("one2many", "e2e"):
        d = eval_root / f"{run_name}_test_{head}"
        for src, dst in (
            ("BoxPR_curve.png", "PR_curve.png"),
            ("BoxF1_curve.png", "F1_curve.png"),
            ("BoxP_curve.png", "P_curve.png"),
            ("BoxR_curve.png", "R_curve.png"),
            ("confusion_matrix.png", "confusion_matrix.png"),
            ("confusion_matrix_normalized.png", "confusion_matrix_normalized.png"),
            ("val_batch0_pred.jpg", "val_batch0_pred.jpg"),
        ):
            p = d / src
            if p.exists():
                shutil.copy2(p, charts / f"test_{head}_{dst}")


def write_summary(metrics: dict, run_dir: Path, out_dir: Path) -> None:
    lines = ["# YOLO26n fine-tune report", ""]
    lines.append(f"- weights: `{metrics['weights']}`")
    lines.append(f"- test split: {metrics['split']}, imgsz={metrics['imgsz']}")
    lines.append("")
    lines.append("## Test metrics")
    lines.append("")
    lines.append("| head | mAP50 | mAP50-95 | Precision | Recall |")
    lines.append("|---|---|---|---|---|")
    for head in ("one2many", "e2e"):
        m = metrics["heads"][head]["mAP"]
        lines.append(
            f"| {head} | {m['map50']:.4f} | {m['map50_95']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} |"
        )
    lines.append("")
    lines.append(f"## Per-class (one-to-many, test)")
    lines.append("")
    lines.append("| class | AP50 | AP50-95 | Precision | Recall |")
    lines.append("|---|---|---|---|---|")
    for name in CLASS_NAMES:
        c = metrics["heads"]["one2many"]["mAP"]["per_class"][name]
        lines.append(f"| {name} | {c['ap50']:.4f} | {c['ap50_95']:.4f} | {c['precision']:.4f} | {c['recall']:.4f} |")
    lines.append("")
    conf = metrics["conf_operational"]
    lines.append(f"## Operational P/R at conf={conf} (test)")
    lines.append("")
    lines.append("| head | Precision | Recall | mAP50 | mAP50-95 |")
    lines.append("|---|---|---|---|---|")
    for head in ("one2many", "e2e"):
        m = metrics["heads"][head][f"at_conf_{conf}"]
        lines.append(f"| {head} | {m['precision']:.4f} | {m['recall']:.4f} | {m['map50']:.4f} | {m['map50_95']:.4f} |")
    lines.append("")
    lines.append("## Per-source test metrics (one-to-many)")
    lines.append("")
    lines.append("| source | mAP50 | mAP50-95 | Precision | Recall |")
    lines.append("|---|---|---|---|---|")
    for source in ("A", "B"):
        m = metrics["per_source"][source]
        lines.append(f"| {source} | {m['map50']:.4f} | {m['map50_95']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} |")
    lines.append("")
    lines.append("## Charts")
    lines.append("")
    for name in (
        "training_curves.png",
        "training_results_ultralytics.png",
        "per_class_metrics.png",
        "head_comparison.png",
        "per_source_metrics.png",
        "test_one2many_PR_curve.png",
        "test_one2many_F1_curve.png",
        "test_one2many_P_curve.png",
        "test_one2many_R_curve.png",
        "test_one2many_confusion_matrix.png",
        "test_one2many_confusion_matrix_normalized.png",
        "test_one2many_val_batch0_pred.jpg",
        "test_e2e_PR_curve.png",
        "test_e2e_confusion_matrix.png",
        "predictions_one2many.jpg",
        "predictions_e2e.jpg",
    ):
        if (out_dir / "charts" / name).exists():
            lines.append(f"- `charts/{name}`")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"summary -> {out_dir / 'summary.md'}")


def main() -> None:
    args = parse_args()
    run_dir = ROOT / args.run_dir
    out_dir = ROOT / args.out
    charts = out_dir / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((ROOT / args.metrics).read_text())

    training_curves(run_dir, charts / "training_curves.png")
    per_class_chart(metrics, charts / "per_class_metrics.png")
    head_comparison_chart(metrics, charts / "head_comparison.png")
    per_source_chart(metrics, charts / "per_source_metrics.png")
    copy_plots(run_dir, metrics, charts)
    write_summary(metrics, run_dir, out_dir)


if __name__ == "__main__":
    main()
