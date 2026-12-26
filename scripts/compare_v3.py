#!/usr/bin/env python3
"""Compare v2_960 vs v3_960 on the v2 clean test (40) and the new example test (72).

Required metrics files:
    reports/v2_960/metrics.json          v2_960 on v2 test (A+B, 40)
    reports/v3eval/v2test/metrics.json   v3_960 on v2 test (A+B, 40)
    reports/v3eval/v2_960/metrics.json   v2_960 on v3 test (per_source E = 72 example images)
    reports/v3_960/metrics.json          v3_960 on v3 test (112 = A+B+E)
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
COLORS = {"v2": "#3498db", "v3": "#2ecc71"}


def load(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"missing metrics: {path}")
    return json.loads(path.read_text())


def run_info(name: str) -> str:
    csv_path = ROOT / "runs" / "detect" / name / "results.csv"
    if not csv_path.exists():
        return ""
    rows = list(csv.DictReader(csv_path.open()))
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    return (
        f"epochs={len(rows)}, best epoch={best['epoch']}, "
        f"val mAP50={float(best['metrics/mAP50(B)']):.4f}, "
        f"val mAP50-95={float(best['metrics/mAP50-95(B)']):.4f}"
    )


def grouped_bars(ax, groups: list[str], series: list[tuple[str, list[float], str]], title: str, ymax: float = 1.05):
    x = np.arange(len(groups))
    w = 0.36
    n = len(series)
    for i, (label, vals, color) in enumerate(series):
        off = (i - (n - 1) / 2) * w
        bars = ax.bar(x + off, vals, w, label=label, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylim(0, ymax)
    ax.set_title(title, fontsize=10.5)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.3)


def main() -> None:
    v2_on_v2 = load(REPORTS / "v2_960" / "metrics.json")
    v3_on_v2 = load(REPORTS / "v3eval" / "v2test" / "metrics.json")
    v2_on_v3 = load(REPORTS / "v3eval" / "v2_960" / "metrics.json")
    v3_on_v3 = load(REPORTS / "v3_960" / "metrics.json")

    v2_on_ex = {"heads": {"one2many": {"mAP": v2_on_v3["per_source"]["E"]}}, "per_source": {}}
    v3_on_ex_E = v3_on_v3["per_source"]["E"]
    v3_on_ex = {"heads": {"one2many": {"mAP": v3_on_ex_E}}}

    keys = ["map50", "map50_95", "precision", "recall"]
    names = ["mAP50", "mAP50-95", "Precision", "Recall"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10))
    m2 = v2_on_v2["heads"]["one2many"]["mAP"]
    m3 = v3_on_v2["heads"]["one2many"]["mAP"]
    grouped_bars(
        axes[0, 0], names,
        [("v2_960 (v2 labels)", [m2[k] for k in keys], COLORS["v2"]),
         ("v3_960 (v3: +examples)", [m3[k] for k in keys], COLORS["v3"])],
        "v2 clean test (40 images: A 19 + B 21)",
    )

    m2e = v2_on_ex["heads"]["one2many"]["mAP"]
    m3e = v3_on_ex["heads"]["one2many"]["mAP"]
    grouped_bars(
        axes[0, 1], names,
        [("v2_960 (not trained on examples)", [m2e[k] for k in keys], COLORS["v2"]),
         ("v3_960 (trained on examples)", [m3e[k] for k in keys], COLORS["v3"])],
        "example test (72 images, held out from v3 training)",
    )

    cls_names = ["display AP50", "serial AP50", "serial AP50-95"]
    def cls_vals(m):
        return [m["per_class"]["display"]["ap50"], m["per_class"]["serial"]["ap50"],
                m["per_class"]["serial"]["ap50_95"]]
    grouped_bars(
        axes[1, 0], cls_names,
        [("v2_960", cls_vals(m2e), COLORS["v2"]),
         ("v3_960", cls_vals(m3e), COLORS["v3"])],
        "example test - per-class AP (one-to-many)",
    )

    grouped_bars(
        axes[1, 1], cls_names,
        [("v2_960", cls_vals(m2), COLORS["v2"]),
         ("v3_960", cls_vals(m3), COLORS["v3"])],
        "v2 clean test - per-class AP (one-to-many)",
    )

    fig.suptitle("v3_960: fine-tune on v2 + human-reviewed example photos", fontsize=14)
    fig.tight_layout()
    out_chart = REPORTS / "charts" / "v3_vs_v2_comparison.png"
    out_chart.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_chart, dpi=130)
    plt.close(fig)
    print("chart ->", out_chart)

    # ---------- markdown ----------
    L = ["# v3 report - YOLO26n fine-tuned with the reviewed example photos", ""]
    L.append("Dataset v3 = v2 (A + corrected B) + 724 unique example photos "
             "(`example/` 758 files minus 34 exact duplicate copies).")
    L.append("Examples split (seed 42, stratified): train 580 (incl. 9 empty background), val 72, test 72.")
    L.append("The v2 test split (40 images: A 19 + B 21) is untouched; the 72 example test photos were never seen in training.")
    L.append("")
    L.append("## 1) v3 test overall (112 images: A 19 + B 21 + E 72, one-to-many unless noted)")
    L.append("")
    L.append("| head / setting | mAP50 | mAP50-95 | Precision | Recall |")
    L.append("|---|---|---|---|---|")
    for head in ("one2many", "e2e"):
        m = v3_on_v3["heads"][head]["mAP"]
        L.append(f"| {head} | {m['map50']:.4f} | {m['map50_95']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} |")
    conf = v3_on_v3["conf_operational"]
    for head in ("one2many", "e2e"):
        m = v3_on_v3["heads"][head][f"at_conf_{conf}"]
        L.append(f"| {head} @conf {conf} | {m['map50']:.4f} | {m['map50_95']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} |")
    L.append("")
    L.append("Per class (one-to-many, test 112):")
    L.append("")
    L.append("| class | AP50 | AP50-95 | Precision | Recall |")
    L.append("|---|---|---|---|---|")
    for c in ("display", "serial"):
        pc = v3_on_v3["heads"]["one2many"]["mAP"]["per_class"][c]
        L.append(f"| {c} | {pc['ap50']:.4f} | {pc['ap50_95']:.4f} | {pc['precision']:.4f} | {pc['recall']:.4f} |")
    L.append("")
    L.append("Per source (v3 test, one-to-many):")
    L.append("")
    L.append("| source | n | mAP50 | mAP50-95 | Precision | Recall | display AP50 | serial AP50 | serial P | serial R |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    src_n = {"A": 19, "B": 21, "E": 72}
    for s in ("A", "B", "E"):
        e = v3_on_v3["per_source"][s]
        pc = e["per_class"]
        L.append(
            f"| {s} | {src_n[s]} | {e['map50']:.4f} | {e['map50_95']:.4f} | {e['precision']:.4f} | {e['recall']:.4f} | "
            f"{pc['display']['ap50']:.4f} | {pc['serial']['ap50']:.4f} | {pc['serial']['precision']:.4f} | {pc['serial']['recall']:.4f} |"
        )
    L.append("")
    L.append("## 2) v2_960 vs v3_960")
    L.append("")
    L.append("| test set | model | mAP50 | mAP50-95 | Precision | Recall | display AP50 | serial AP50 | serial AP50-95 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for label, m in [
        ("v2 test (40)", m2),
        ("v2 test (40)", m3),
        ("example test (72)", m2e),
        ("example test (72)", m3e),
    ]:
        model = "v2_960" if m is m2 or m is m2e else "v3_960"
        pc = m["per_class"]
        L.append(
            f"| {label} | {model} | {m['map50']:.4f} | {m['map50_95']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"{pc['display']['ap50']:.4f} | {pc['serial']['ap50']:.4f} | {pc['serial']['ap50_95']:.4f} |"
        )
    L.append("")
    L.append("Operational conf=0.25 on v2 test (40 images, one-to-many):")
    L.append("")
    L.append("| model | head | Precision | Recall | mAP50 | mAP50-95 |")
    L.append("|---|---|---|---|---|---|")
    for model, mets in (("v2_960", v2_on_v2), ("v3_960", v3_on_v2)):
        for head in ("one2many", "e2e"):
            op = mets["heads"][head]["at_conf_0.25"]
            L.append(
                f"| {model} | {head} | {op['precision']:.4f} | {op['recall']:.4f} | "
                f"{op['map50']:.4f} | {op['map50_95']:.4f} |"
            )
    L.append("")
    L.append("## 3) Training runs")
    L.append("")
    for name in ("v2_960", "v3_960"):
        info = run_info(name)
        if info:
            L.append(f"- `{name}`: {info}")
    L.append("- `v3_960` was initialised from `models/trained/v2_960_best.pt`, 80 epochs max, patience 20, imgsz 960, batch 8.")
    L.append("")
    L.append("## 4) Label notes")
    L.append("")
    L.append("- Example annotations: 758 reviewed (553 approved, 205 corrected), 92 without serial, 10 with no boxes.")
    L.append("- Duplicate copies `name(1).jpg` collapsed before splitting (30 groups, 34 extra copies removed).")
    L.append("- Example label areas: display median 7.34% of image (p90 11.51%), serial 1.86% (p90 2.98%).")
    L.append("- The first 9 empty (no-meter / unreadable) examples are used as background training images only.")
    L.append("")
    L.append("## 5) Charts")
    L.append("")
    L.append("- `charts/v3_vs_v2_comparison.png`")
    for p in sorted((REPORTS / "v3_960" / "charts").glob("*")):
        L.append(f"- `v3_960/charts/{p.name}`")
    L.append("")
    (REPORTS / "v3_summary.md").write_text("\n".join(L) + "\n")
    print("summary ->", REPORTS / "v3_summary.md")


if __name__ == "__main__":
    main()
