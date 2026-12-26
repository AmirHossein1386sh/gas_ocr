#!/usr/bin/env python3
"""Train the 4-class image orientation classifier (0/90/180/270 clockwise).

Uses system Python (torch). Run:
    python3 scripts/train_orientation.py

Training bases (all upright):
  * v3 train photos with reliable serial-OCR pseudo-orientation (valid digits,
    decisive rotation scores) -- covers upright and upside-down photos;
  * all source-B train photos from the reviewed detector dataset (hard,
    low-contrast meter photos taken upright by phone; the previous model
    wrongly classified several such photos as 180).

The model uses an aspect-preserving letterbox to 256x256, limited geometric
augmentation (camera roll +-15 deg, perspective, scale/crop, low-res
simulation) that never mirrors the image, and photometric augmentation.
It is evaluated on balanced 4-way synthetic rotations of held-out bases.
A scalar temperature is fitted on the validation split for probability
calibration and stored in the ONNX metadata.

Outputs:
    models/trained/orientation_4class.pt
    assets/engine/v1/orientation_4class.onnx
    reports/engine/orientation_metrics.json
"""

from __future__ import annotations

import collections
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gas_engine.image_io import rotate_correct  # noqa: E402
from gas_engine.orientation import LETTERBOX_FILL, letterbox_rgb, normalize_letterbox  # noqa: E402

V3 = ROOT / "data" / "processed" / "gas_meter_det_v3"
PSEUDO = V3 / "orientation_pseudo.json"
PSEUDO_EVAL = V3 / "orientation_pseudo_eval.json"
OUT_CKPT = ROOT / "models" / "trained" / "orientation_4class.pt"
OUT_ONNX = ROOT / "assets" / "engine" / "v1" / "orientation_4class.onnx"
OUT_METRICS = ROOT / "reports" / "engine" / "orientation_metrics.json"
IMGSZ = 256
SEED = 42
MAX_SIDE = 512


def log(*a):
    print(*a, flush=True)


def valid_digits(t: str) -> bool:
    t = t or ""
    dg = re.sub(r"\D", "", t)
    return 8 <= len(dg) <= 16 and len(dg) >= 0.8 * max(1, len(t))


def read_rgb(path: Path) -> np.ndarray | None:
    try:
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        rgb = np.asarray(im, dtype=np.uint8)
        h, w = rgb.shape[:2]
        scale = MAX_SIDE / float(max(h, w))
        if scale < 1.0:
            rgb = cv2.resize(rgb, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(rgb)
    except Exception:
        return None


def upright_base(rgb: np.ndarray, c: int) -> np.ndarray:
    if c % 4 == 0:
        return rgb
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    bgr = rotate_correct(bgr, int(c) % 4)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_train_bases() -> tuple[list[dict], dict]:
    """All upright training bases (reliable pseudo + source-B upright prior)."""
    pseudo = json.loads(PSEUDO.read_text())
    bases: list[dict] = []
    seen: set[str] = set()
    stats = collections.Counter()

    for f, v in sorted(pseudo.items()):
        if v.get("split") != "train":
            continue
        scores = v.get("scores", [])
        if not scores:
            continue
        eff = sorted([s + (0.2 if valid_digits(t) and s >= 0.5 else 0.0) for s, t in scores], reverse=True)
        reliable = bool(valid_digits(v.get("text", "")) and v.get("conf", 0) >= 0.75 and len(eff) > 1 and eff[0] - eff[1] >= 0.1)
        permissive = bool(valid_digits(v.get("text", "")) and v.get("conf", 0) >= 0.60 and len(eff) > 1 and eff[0] - eff[1] >= 0.05)
        if not (reliable or permissive):
            continue
        rgb = read_rgb(V3 / "images" / "train" / f)
        if rgb is None:
            continue
        c = int(v["c"])
        bases.append({"file": f, "img": upright_base(rgb, c), "source": v.get("source", f.split("_")[0]), "label_src": "serial_reliable" if reliable else "serial_permissive", "pseudo_c": c})
        seen.add(f)
        stats["pseudo_reliable" if reliable else "pseudo_permissive"] += 1
        stats[f"pseudo_c{c}"] += 1

    # Source-B train photos are upright phone photos in the reviewed detector
    # dataset (contact-sheet verified; camera roll only, no 90/180/270 photos).
    b_files = sorted(p.name for p in (V3 / "images" / "train").glob("B_*.jpg"))
    for f in b_files:
        if f in seen:
            continue
        rgb = read_rgb(V3 / "images" / "train" / f)
        if rgb is None:
            continue
        bases.append({"file": f, "img": rgb, "source": "B", "label_src": "b_upright_prior", "pseudo_c": 0})
        seen.add(f)
        stats["b_upright_prior"] += 1
        stats["b_prior_c0"] += 1
    return bases, dict(stats)


def load_eval_bases() -> list[dict]:
    """Reliable pseudo-orientation bases from val/test splits (not trained on)."""
    pseudo = {}
    if PSEUDO_EVAL.exists():
        pseudo.update(json.loads(PSEUDO_EVAL.read_text()))
    bases = []
    for f, v in sorted(pseudo.items()):
        if v.get("split") == "train":
            continue
        scores = v.get("scores", [])
        if not scores:
            continue
        eff = sorted([s + (0.2 if valid_digits(t) and s >= 0.5 else 0.0) for s, t in scores], reverse=True)
        if not (valid_digits(v.get("text", "")) and v.get("conf", 0) >= 0.75 and len(eff) > 1 and eff[0] - eff[1] >= 0.1):
            continue
        split = v.get("split", "test")
        rgb = read_rgb(V3 / "images" / split / f)
        if rgb is None:
            continue
        c = int(v["c"])
        bases.append({"file": f, "img": upright_base(rgb, c), "source": v.get("source"), "split": split, "pseudo_c": c})
    return bases


# ------------------------------------------------------------- augmentation
def geom_aug(rgb: np.ndarray, rng: random.Random) -> np.ndarray:
    """Limited geometric augmentation that preserves upright orientation."""
    h, w = rgb.shape[:2]
    img = rgb
    # 1) camera roll + scale + translation
    angle = rng.uniform(-15.0, 15.0)
    scale = rng.uniform(0.86, 1.06)
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    M[0, 2] += rng.uniform(-0.035, 0.035) * w
    M[1, 2] += rng.uniform(-0.035, 0.035) * h
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    # 2) mild perspective jitter
    if rng.random() < 0.5:
        d = 0.022
        src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        dst = src.copy()
        for i in range(4):
            dst[i, 0] += rng.uniform(-d, d) * w
            dst[i, 1] += rng.uniform(-d, d) * h
        P = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, P, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    # 3) low-resolution simulation (mimics tiny serial text in hard photos)
    if rng.random() < 0.20:
        f = rng.uniform(0.45, 0.75)
        small = cv2.resize(img, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(img)


def photo_aug(boxed: np.ndarray, rng: random.Random) -> np.ndarray:
    """Photometric augmentation on the letterboxed uint8 RGB image."""
    x = boxed.astype(np.float32)
    if rng.random() < 0.12:
        g = cv2.cvtColor(boxed, cv2.COLOR_RGB2GRAY)
        x = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB).astype(np.float32)
    alpha = rng.uniform(0.75, 1.28)
    beta = rng.uniform(-28.0, 28.0)
    x = x * alpha + beta
    gamma = rng.uniform(0.70, 1.45)
    x = 255.0 * np.power(np.clip(x, 0, 255) / 255.0, gamma)
    if rng.random() < 0.25:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.4, 1.3))
    if rng.random() < 0.45:
        x = x + np.random.normal(0.0, rng.uniform(2.0, 10.0), x.shape).astype(np.float32)
    if rng.random() < 0.15:
        # chalk/glare-like bright patch
        cx, cy = rng.randint(0, IMGSZ - 1), rng.randint(0, IMGSZ - 1)
        r = rng.randint(18, 70)
        yy, xx = np.ogrid[:IMGSZ, :IMGSZ]
        mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r
        x[mask] = np.clip(x[mask] + rng.uniform(20.0, 70.0), 0, 255)
    return np.clip(x, 0, 255).astype(np.uint8)


class OriDataset(Dataset):
    def __init__(self, bases: list[dict], train: bool = True, repeats: int = 2, seed: int = SEED):
        self.bases = bases
        self.train = bool(train)
        self.repeats = int(repeats)
        self.seed = int(seed)
        self.rng = random.Random(seed + (0 if self.train else 777))

    def __len__(self):
        return len(self.bases) * 4 * self.repeats

    def __getitem__(self, idx):
        base_idx = (idx // 4) % len(self.bases)
        rot = idx % 4
        rgb = self.bases[base_idx]["img"]
        if self.train:
            rgb = geom_aug(rgb, self.rng)
        img = np.rot90(rgb, k=-rot)  # clockwise by rot*90
        boxed = letterbox_rgb(np.ascontiguousarray(img), IMGSZ, LETTERBOX_FILL)
        if self.train:
            boxed = photo_aug(boxed, self.rng)
        x = normalize_letterbox(boxed)[0]
        return torch.from_numpy(x), rot


class OrientationNet(nn.Module):
    def __init__(self, num_classes: int = 4):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 24), block(24, 48), block(48, 96), block(96, 160), block(160, 224))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.1), nn.Linear(224, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


@torch.no_grad()
def collect_logits(model, bases, device, batch_size=96) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    xs, ys = [], []
    for rot in range(4):
        imgs = [letterbox_rgb(np.ascontiguousarray(np.rot90(b["img"], k=-rot)), IMGSZ, LETTERBOX_FILL) for b in bases]
        batch = np.stack([normalize_letterbox(im)[0] for im in imgs]).astype(np.float32)
        for i in range(0, len(batch), batch_size):
            x = torch.from_numpy(batch[i : i + batch_size]).to(device)
            xs.append(model(x).cpu().numpy())
            ys.append(np.full(len(x), rot, dtype=np.int64))
    return np.concatenate(xs), np.concatenate(ys)


def acc_from_logits(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> tuple[float, list[list[int]]]:
    pred = (logits / float(temperature)).argmax(1)
    cm = np.zeros((4, 4), dtype=np.int64)
    for t, p in zip(labels, pred):
        cm[int(t), int(p)] += 1
    return float(np.trace(cm)) / max(1, int(cm.sum())), cm.tolist()


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    z = torch.tensor(logits, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.4, 3.0, 131):
        nll = float(F.cross_entropy(z / float(t), y).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return round(float(best_t), 4)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bases, base_stats = load_train_bases()
    log(f"training bases: {len(bases)} stats={base_stats}")
    # Stratified split by source group so B hard photos are in both train/val.
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for b in bases:
        g = "B" if b["source"] == "B" else ("A" if str(b["source"]).startswith("A") else "E")
        groups[g].append(b)
    rng = random.Random(SEED)
    train_bases, val_bases = [], []
    for g, items in sorted(groups.items()):
        rng.shuffle(items)
        n_val = max(4, int(round(len(items) * 0.12)))
        val_bases += items[:n_val]
        train_bases += items[n_val:]
    test_bases = load_eval_bases()
    val_sources = dict(collections.Counter(b["source"] for b in val_bases))
    log(f"train bases={len(train_bases)} val bases={len(val_bases)} ({val_sources}) eval bases={len(test_bases)} device={device}")

    ds = OriDataset(train_bases, train=True, repeats=2, seed=SEED)
    dl = DataLoader(ds, batch_size=48, shuffle=True, num_workers=4, pin_memory=True, drop_last=False)
    model = OrientationNet().to(device)
    epochs = 28
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.8e-3, total_steps=epochs * len(dl), pct_start=0.15)
    best_acc, best_state, best_ep = -1.0, None, 0
    history = []
    t_start = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, n = 0.0, 0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=0.03)
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += float(loss.item()) * len(x)
            n += len(x)
        val_logits, val_y = collect_logits(model, val_bases, device)
        val_acc, _ = acc_from_logits(val_logits, val_y, 1.0)
        history.append({"epoch": ep, "train_loss": round(tot_loss / max(1, n), 4), "val_acc": round(val_acc, 4)})
        tag = ""
        if val_acc > best_acc:
            best_acc = val_acc
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            tag = " *"
        log(f"epoch {ep:02d}/{epochs} loss={tot_loss / max(1, n):.4f} val_acc={val_acc:.4f}{tag} elapsed={time.time() - t_start:.0f}s")

    assert best_state is not None
    model.load_state_dict(best_state)
    model.cpu().eval()

    val_logits, val_y = collect_logits(model, val_bases, torch.device("cpu"))
    temperature = fit_temperature(val_logits, val_y)
    train_logits, train_y = collect_logits(model, train_bases, torch.device("cpu"))
    train_acc, train_cm = acc_from_logits(train_logits, train_y, temperature)
    val_acc, val_cm = acc_from_logits(val_logits, val_y, temperature)
    test_acc, test_cm, test_by_source = None, None, {}
    if test_bases:
        test_logits, test_y = collect_logits(model, test_bases, torch.device("cpu"))
        test_acc, test_cm = acc_from_logits(test_logits, test_y, temperature)
        pred = (test_logits / temperature).argmax(1)
        ok = pred == test_y
        for src in sorted({str(b["source"]) for b in test_bases}):
            idx = [i for i, b in enumerate(test_bases) for _ in range(4) if str(b["source"]) == src]
            test_by_source[src] = round(float(ok[idx].mean()), 4) if idx else None
        log(f"eval pseudo bases accuracy (temp={temperature}): {test_acc:.4f} on {len(test_bases)} bases by source {test_by_source}")
    log(f"val_acc={val_acc:.4f} temperature={temperature}")

    # Export fixed-shape ONNX.
    OUT_CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "arch": "OrientationNet", "classes": [0, 90, 180, 270], "imgsz": IMGSZ, "temperature": temperature}, OUT_CKPT)
    OUT_ONNX.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, IMGSZ, IMGSZ)
    torch.onnx.export(
        model, dummy, str(OUT_ONNX), input_names=["images"], output_names=["logits"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    m = onnx.load(str(OUT_ONNX))
    onnx.checker.check_model(m)
    for key, val in (
        ("labels", "0,90,180,270"),
        ("imgsz", str(IMGSZ)),
        ("temperature", str(temperature)),
        ("input_name", "images"),
        ("preprocess", "RGB letterbox aspect-preserving fill=114; (x/255-0.5)/0.5; NCHW float32"),
        ("classes", "clockwise rotation of stored image relative to upright (0/90/180/270)"),
    ):
        meta = m.metadata_props.add()
        meta.key = key
        meta.value = val
    onnx.save(m, str(OUT_ONNX))

    metrics = {
        "model": str(OUT_ONNX.relative_to(ROOT)),
        "imgsz": IMGSZ,
        "preprocess": "aspect-preserving letterbox (fill 114, RGB), [-1,1]",
        "temperature": temperature,
        "seeds": {"train_bases": len(train_bases), "val_bases": len(val_bases), "eval_pseudo_bases": len(test_bases)},
        "base_stats": base_stats,
        "val_sources": val_sources,
        "epochs": epochs,
        "best_epoch": best_ep,
        "best_val_acc_uncalibrated": round(best_acc, 4),
        "train_acc": round(train_acc, 4),
        "val_acc": round(val_acc, 4),
        "val_confusion_rows_true_cols_pred": val_cm,
        "train_confusion_rows_true_cols_pred": train_cm,
        "heldout_pseudo_rotation_acc": round(test_acc, 4) if test_acc is not None else None,
        "heldout_pseudo_confusion_rows_true_cols_pred": test_cm,
        "heldout_pseudo_by_source": test_by_source,
        "augmentation": {
            "geometric": "camera roll +-15 deg, scale 0.86-1.06, translate +-3.5%, perspective jitter 2.2% (50%), low-res simulation (20%); no mirroring",
            "photometric": "grayscale (12%), brightness/contrast, gamma 0.70-1.45, blur (25%), gaussian noise (45%), glare patch (15%)",
            "repeats": 2,
        },
        "history": history,
        "note": (
            "4-class orientation model trained on letterboxed 256px inputs. Training bases: reliable serial-OCR pseudo-orientation "
            "train photos plus all upright source-B train photos (hard low-contrast phone photos; contact-sheet verified). "
            "Temperature fitted on held-out validation split; runtime fast-path/TTA/evidence fusion and ambiguity handling "
            "live in gas_engine/pipeline.py with thresholds in configs/engine.yaml."
        ),
    }
    OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.write_text(json.dumps(metrics, indent=2))
    log(json.dumps({k: metrics[k] for k in ("imgsz", "temperature", "seeds", "best_epoch", "train_acc", "val_acc", "heldout_pseudo_rotation_acc", "heldout_pseudo_by_source")}, indent=2))


if __name__ == "__main__":
    main()
