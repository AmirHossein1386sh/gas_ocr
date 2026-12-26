#!/usr/bin/env python3
"""Compare all models on the v2 test split (A test + human-verified B test = 40 images).

Expects metrics produced by scripts/evaluate.py with:
    --data data/processed/gas_meter_det_v2/data.yaml
    baseline_640 -> reports/v2eval/baseline_640/metrics.json   (run-name v2_baseline_640)
    imgsz960     -> reports/v2eval/imgsz960/metrics.json       (run-name v2_imgsz960)
    A_only_960   -> reports/v2eval/A_only_960/metrics.json     (run-name v2_A_only_960)
    v2_960       -> reports/v2_960/metrics.json                (run-name v2_960, with charts)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MODELS = [
    ("baseline_640", "baseline 640\n(A+B noisy)", REPORTS / "v2eval" / "baseline_640" / "metrics.json", "#7f8c9a"),
    ("imgsz960", "imgsz 960\n(A+B noisy)", REPORTS / "v2eval" / "imgsz960" / "metrics.json", "#e67e22"),
    ("A_only_960", "A-only 960\n(clean teacher)", REPORTS / "v2eval" / "A_only_960" / "metrics.json", "#3498db"),
    ("v2_960", "v2 960\n(A + corrected B)", REPORTS / "v2_960" / "metrics.json", "#2ecc71"),
]


def run_info(name: str) -> str:
    csv_path = ROOT / "runs" / "detect" / name / "results.csv"
    if not csv_path.exists():
        return ""
    rows = list(csv.DictReader(csv_path.open()))
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    return (
        f"epochs={len(rows)}, best epoch={best['epoch']}, "
        f"val mAP50={float(best['metrics/mAP50(B)']):.4f}, val mAP50-95={float(best['metrics/mAP50-95(B)']):.4f}"
    )


def main() -> None:
    data = {}
    for key, label, path, color in MODELS:
        if not path.exists():
            raise SystemExit(f"missing metrics: {path}")
        data[key] = json.loads(path.read_text())

    # ---------- chart ----------
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10))
    w = 0.2
    colors = [m[3] for m in MODELS]
    xlabels = [m[1].replace("\n", " ") for m in MODELS]
    legend_labels = [m[1].replace("\n", " ") for m in MODELS]

    ax = axes[0, 0]
    keys = ["map50", "map50_95", "precision", "recall"]
    names = ["mAP50", "mAP50-95", "Precision", "Recall"]
    x = np.arange(len(keys))
    for i, (key, _, _, col) in enumerate(MODELS):
        m = data[key]["heads"]["one2many"]["mAP"]
        vals = [m[k] for k in keys]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, color=col, label=legend_labels[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 1.1)
    ax.set_title("Test overall (40 images, clean labels, one-to-many)")
    ax.legend(fontsize=7.5, loc="lower left"); ax.grid(axis="y", alpha=0.3)

    ax = axes[0, 1]
    classes = ["display", "serial"]
    x = np.arange(len(classes))
    for i, (key, _, _, col) in enumerate(MODELS):
        pc = data[key]["heads"]["one2many"]["mAP"]["per_class"]
        vals = [pc[c]["ap50"] for c in classes]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, color=col, label=legend_labels[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(["display AP50", "serial AP50"]); ax.set_ylim(0, 1.1)
    ax.set_title("Test per-class AP50 (one-to-many)")
    ax.legend(fontsize=7.5, loc="lower left"); ax.grid(axis="y", alpha=0.3)

    ax = axes[1, 0]
    sources = ["A", "B"]
    x = np.arange(len(sources))
    for i, (key, _, _, col) in enumerate(MODELS):
        ps = data[key]["per_source"]
        vals = [ps[s]["map50"] for s in sources]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, color=col, label=legend_labels[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(["source A (19 imgs)", "source B (21 imgs)"]); ax.set_ylim(0, 1.1)
    ax.set_title("Test mAP50 per source (one-to-many)")
    ax.legend(fontsize=7.5, loc="lower left"); ax.grid(axis="y", alpha=0.3)

    ax = axes[1, 1]
    for i, (key, _, _, col) in enumerate(MODELS):
        ps = data[key]["per_source"]
        vals = [ps[s]["per_class"]["serial"]["ap50"] for s in sources]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, color=col, label=legend_labels[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(["source A", "source B"]); ax.set_ylim(0, 1.1)
    ax.set_title("Test serial AP50 per source (one-to-many)")
    ax.legend(fontsize=7.5, loc="lower left"); ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Gas-meter detector: evaluation on v2 test (source B labels human-verified)", fontsize=14)
    fig.tight_layout()
    out_chart = REPORTS / "charts" / "v2_test_comparison.png"
    out_chart.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_chart, dpi=130)
    plt.close(fig)
    print("chart ->", out_chart)

    # ---------- markdown ----------
    v2 = data["v2_960"]
    L = ["# v2 report - YOLO26n fine-tune on A + corrected source B", ""]
    L.append("Test split: 40 images (A 19 + B 21), all source-B boxes human-reviewed.")
    L.append("")
    L.append("## Test metrics (one-to-many head)")
    L.append("")
    L.append("| model | mAP50 | mAP50-95 | Precision | Recall |")
    L.append("|---|---|---|---|---|")
    for key, label, _, _ in MODELS:
        m = data[key]["heads"]["one2many"]["mAP"]
        L.append(f"| {label.replace(chr(10), ' ')} | {m['map50']:.4f} | {m['map50_95']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} |")
    L.append("")
    L.append("## Per-class AP50 / AP50-95 (one-to-many, test)")
    L.append("")
    L.append("| model | display AP50 | display AP50-95 | serial AP50 | serial AP50-95 | serial P | serial R |")
    L.append("|---|---|---|---|---|---|---|")
    for key, label, _, _ in MODELS:
        pc = data[key]["heads"]["one2many"]["mAP"]["per_class"]
        d, s = pc["display"], pc["serial"]
        L.append(
            f"| {label.replace(chr(10), ' ')} | {d['ap50']:.4f} | {d['ap50_95']:.4f} | {s['ap50']:.4f} | {s['ap50_95']:.4f} | "
            f"{s['precision']:.4f} | {s['recall']:.4f} |"
        )
    L.append("")
    L.append("## Per-source test metrics (one-to-many)")
    L.append("")
    L.append("| model | source | mAP50 | mAP50-95 | Precision | Recall | display AP50 | serial AP50 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for key, label, _, _ in MODELS:
        ps = data[key]["per_source"]
        for s in ("A", "B"):
            e = ps[s]
            L.append(
                f"| {label.replace(chr(10), ' ')} | {s} | {e['map50']:.4f} | {e['map50_95']:.4f} | {e['precision']:.4f} | "
                f"{e['recall']:.4f} | {e['per_class']['display']['ap50']:.4f} | {e['per_class']['serial']['ap50']:.4f} |"
            )
    L.append("")
    conf = v2["conf_operational"]
    L.append(f"## v2_960 heads and operational threshold (conf={conf})")
    L.append("")
    L.append("| head | mAP50 | mAP50-95 | Precision | Recall |")
    L.append("|---|---|---|---|---|")
    for head in ("one2many", "e2e"):
        m = v2["heads"][head]["mAP"]
        L.append(f"| {head} | {m['map50']:.4f} | {m['map50_95']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} |")
    for head in ("one2many", "e2e"):
        m = v2["heads"][head][f"at_conf_{conf}"]
        L.append(f"| {head} @conf {conf} | {m['map50']:.4f} | {m['map50_95']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} |")
    L.append("")
    L.append("## Training runs")
    L.append("")
    for name in ("baseline_640", "imgsz960", "A_only_960", "v2_960"):
        info = run_info(name)
        if info:
            L.append(f"- `{name}`: {info}")
    L.append("")
    L.append("## Notes")
    L.append("")
    L.append("- baseline_640, imgsz960 and A_only_960 were trained WITHOUT the corrected source-B labels; they are re-evaluated here on the clean v2 test labels for a fair comparison.")
    L.append("- Source-B labels before correction: 74% of images had a box >15% of image area and 39.4% of images with both boxes had display/serial IoU>0.3. After review: display median area 2.36%, serial 0.75% of image, zero overlap >0.3, and only 0.5% of images keep a >15% box.")
    L.append("- Previous full-test numbers (baseline/imgsz960) were measured against the noisy source-B labels and are not comparable to this table.")
    L.append("")
    L.append("## Charts")
    L.append("")
    for p in sorted((REPORTS / "v2_960" / "charts").glob("*")):
        L.append(f"- `v2_960/charts/{p.name}`")
    L.append("- `charts/v2_test_comparison.png`")
    L.append("- `charts/label_fix_B_before_after.png`")
    L.append("")
    (REPORTS / "v2_summary.md").write_text("\n".join(L) + "\n")
    print("summary ->", REPORTS / "v2_summary.md")


if __name__ == "__main__":
    main()
