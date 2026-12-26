#!/usr/bin/env python3
"""Train the tiny per-slot multi-head CNN for mechanical display wheels.

Uses system Python (PyTorch + CUDA):
    python3 scripts/train_slot_classifier.py

The model reads one grayscale slot crop (48x40, per-image contrast
normalisation) and outputs three logit vectors:

  * ``state`` (3): aligned wheel / mid-roll transition / unreadable slot
  * ``digit`` (10): digit when the wheel is aligned
  * ``pair``  (10): lower digit ``d`` of a transition ``d -> (d+1) % 10``

Aligned training slots come from ``scripts/mine_slot_dataset.py`` (v3 train
split pseudo-labels, split by image).  Unreadable slots are the mined slots
whose per-variant OCR never produced a valid single digit, plus synthetic
corruptions (blank/blur/noise/occlusion).  Transition slots are synthesised
from pairs of real aligned slots with consecutive digits by stitching the two
halves of the digits (both vertical orders, varying seam position, blur, noise
and phase shift) so the model learns the mid-roll appearance instead of being
forced to pick one of the two digits.  The lower-digit reading policy is
implemented in the engine, not in this model.

Outputs:
    models/trained/slot_digit_cnn.pt
    assets/engine/v1/slot_digit_cnn.onnx
    reports/engine/slot_classifier_metrics.json
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
SLOT_DIR = ROOT / "data" / "processed" / "slot_dataset"
OUT_CKPT = ROOT / "models" / "trained" / "slot_digit_cnn.pt"
OUT_ONNX = ROOT / "assets" / "engine" / "v1" / "slot_digit_cnn.onnx"
OUT_METRICS = ROOT / "reports" / "engine" / "slot_classifier_metrics.json"
CROP_H, CROP_W = 48, 40
SEED = 42
NUM_CLASSES = 10
STATES = ("aligned", "transition", "unreadable")
ST_ALIGNED, ST_TRANSITION, ST_UNREADABLE = 0, 1, 2


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------- data
def load_samples(args) -> tuple[list[dict], list[dict], dict]:
    raw = []
    shards = sorted(SLOT_DIR.glob("shard_*.json"))
    if not shards:
        raise SystemExit(f"no shards in {SLOT_DIR}; run scripts/mine_slot_dataset.py first")
    for jp in shards:
        meta = json.loads(jp.read_text())
        npz = np.load(jp.with_suffix(".npz"))
        images = npz["images"]
        idx = 0
        for m in meta:
            for s in m["slots"]:
                if idx >= len(images):
                    break
                img = images[idx]
                idx += 1
                raw.append({"img": img, "meta": m, "slot": s})
        if idx != len(images):
            log(f"warning: shard {jp.name} used {idx}/{len(images)} images")

    kept: list[dict] = []
    unreadable: list[dict] = []
    stats = collections.Counter()
    for item in raw:
        m, s = item["meta"], item["slot"]
        slot = int(s["slot"])
        label = str(s.get("label", ""))
        conf = float(s.get("label_conf", 0.0) or 0.0)
        valid = bool(label.isdigit() and len(label) == 1)
        stats["raw_total"] += 1
        good_grid = int(m.get("grid_valid5", 0)) >= 5 and float(m.get("grid_mean5", 0.0)) >= args.min_grid_mean
        item["slot_index"] = slot
        item["file"] = m["file"]
        item["source"] = m.get("source", "?")
        if not valid:
            stats["drop_invalid"] += 1
            if good_grid:
                # Real unreadable/rolling/out-of-frame slots from otherwise
                # well-aligned grids become the unreadable training class.
                unreadable.append(item)
            else:
                stats["unreadable_bad_grid"] += 1
            continue
        if not good_grid:
            stats["drop_grid"] += 1
            continue
        if slot < 5:
            if conf < args.min_black_conf:
                stats["drop_black_conf"] += 1
                continue
        else:
            if conf < args.min_red_conf:
                stats["drop_red_conf"] += 1
                continue
            if args.red_unanimous and not bool(s.get("unanimous", False)):
                stats["drop_red_not_unanimous"] += 1
                continue
        item["label_int"] = int(label)
        kept.append(item)
    return kept, unreadable, dict(stats)


def gray48(rgb: np.ndarray) -> np.ndarray:
    """RGB slot (48x40) -> grayscale uint8 (48x40)."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    if g.shape[:2] != (CROP_H, CROP_W):
        g = cv2.resize(g, (CROP_W, CROP_H), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(g)


def to_tensor(g: np.ndarray) -> torch.Tensor:
    f = g.astype(np.float32) / 255.0
    mean = float(f.mean())
    std = float(f.std())
    x = (f - mean) / (std + 0.06)
    x = np.clip(x, -4.0, 4.0).astype(np.float32)
    return torch.from_numpy(x[None, :, :])


def augment_gray(g: np.ndarray, rng: random.Random, max_shift_y: float = 5.0) -> np.ndarray:
    """Geometric + photometric jitter for aligned/transition slot crops."""
    h, w = g.shape
    g = g.astype(np.float32)
    if rng.random() < 0.85:
        angle = rng.uniform(-5.0, 5.0)
        scale = rng.uniform(0.90, 1.10)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        M[0, 2] += rng.uniform(-2.5, 2.5)
        M[1, 2] += rng.uniform(-max_shift_y, max_shift_y)
        g = cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    alpha = rng.uniform(0.55, 1.45)
    beta = rng.uniform(-30.0, 30.0)
    g = np.clip(g * alpha + beta, 0, 255)
    gamma = rng.uniform(0.60, 1.55)
    g = 255.0 * np.power(g / 255.0, gamma)
    if rng.random() < 0.35:
        clip = rng.uniform(1.2, 4.0)
        g = cv2.createCLAHE(clipLimit=clip, tileGridSize=(4, 4)).apply(np.clip(g, 0, 255).astype(np.uint8)).astype(np.float32)
    if rng.random() < 0.25:
        g = cv2.GaussianBlur(g, (0, 0), rng.uniform(0.4, 1.2))
    if rng.random() < 0.5:
        g = g + np.random.normal(0.0, rng.uniform(1.5, 9.0), g.shape).astype(np.float32)
    if rng.random() < 0.12:
        x1 = rng.randint(0, w - 1)
        x2 = min(w, x1 + rng.randint(2, 7))
        g[:, x1:x2] *= rng.choice([0.25, 0.55, 0.85])
    return np.clip(g, 0, 255).astype(np.uint8)


def corrupt_unreadable(g: np.ndarray, rng: random.Random) -> np.ndarray:
    """Synthetic unreadable slot (blank, heavy blur, contrast loss, occlusion)."""
    g = g.astype(np.float32)
    mode = rng.random()
    if mode < 0.20:
        g = np.full_like(g, rng.uniform(30.0, 225.0))
    elif mode < 0.45:
        g = cv2.GaussianBlur(g, (0, 0), rng.uniform(2.0, 4.5))
    elif mode < 0.65:
        g = 128.0 + (g - g.mean()) * rng.uniform(0.05, 0.30)
    elif mode < 0.85:
        # Strong horizontal/vertical partial occlusion crossing the middle.
        if rng.random() < 0.5:
            y = rng.randint(8, CROP_H - 9)
            g[y - 3 : y + 4, :] = rng.uniform(10.0, 240.0)
        else:
            x = rng.randint(6, CROP_W - 7)
            g[:, x - 3 : x + 4] = rng.uniform(10.0, 240.0)
    else:
        g = g + np.random.normal(0.0, rng.uniform(25.0, 60.0), g.shape)
    return np.clip(g, 0, 255).astype(np.uint8)


def synth_transition(
    g_d: np.ndarray,
    g_e: np.ndarray,
    rng: random.Random | None = None,
    split: float | None = None,
    order: bool | None = None,
    jitter: bool = True,
) -> np.ndarray:
    """Stitch two consecutive digits into a mid-roll wheel slot (48x40 uint8).

    g_d is the lower digit ``d`` and g_e the next digit ``(d+1) % 10``.  The
    physical roll can show the old digit on top and the new one below or the
    other way round (camera/meter design), so both orders are valid samples of
    the same unordered pair.
    """
    H, W = g_d.shape
    if split is None:
        u = int(round(rng.uniform(0.30, 0.70) * H))
    else:
        u = int(round(float(split) * H))
    u = max(8, min(H - 8, u))
    if order is None:
        order = bool(rng.random() < 0.5)
    top, bot = (g_e, g_d) if order else (g_d, g_e)
    out = np.concatenate([top[:u], bot[u:]], axis=0).astype(np.float32)
    # Soft seam so the stitch does not look like a hard cut.
    if rng is not None and rng.random() < 0.5:
        k = max(1, int(round(rng.uniform(1.0, 2.5))))
        if u - k >= 0 and u + k <= H:
            blur = cv2.GaussianBlur(out, (0, 0), 1.0)
            out[u - k : u + k] = blur[u - k : u + k]
    g = np.clip(out, 0, 255).astype(np.uint8)
    if jitter:
        # A rolling wheel is rarely perfectly centred; shift the whole crop a
        # little vertically/horizontally so the model does not depend on the
        # seam sitting at the exact middle row.
        H, W = g.shape
        dy = rng.uniform(-3.0, 3.0) if rng is not None else 0.0
        dx = rng.uniform(-2.0, 2.0) if rng is not None else 0.0
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        g = cv2.warpAffine(g, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return np.ascontiguousarray(g)


class MixedSlotDataset(Dataset):
    """Aligned slots + synthetic mid-roll transitions + unreadable slots."""

    def __init__(self, samples: list[dict], unreadable: list[dict], train: bool, seed: int = SEED, eval_items: bool = False):
        self.samples = samples
        self.unreadable = unreadable
        self.train = bool(train and not eval_items)
        self.eval_items = eval_items
        self.rng = random.Random(seed + (0 if self.train else 1000))
        self.grays = [gray48(s["img"]) for s in samples]
        self.un_grays = [gray48(s["img"]) for s in unreadable]
        self.pools: dict[int, list[int]] = collections.defaultdict(list)
        for i, s in enumerate(samples):
            self.pools[int(s["label_int"])].append(i)
        self.n = len(samples)
        self.m = len(unreadable)

    def __len__(self) -> int:
        # aligned (n) + transition (2n deterministic in eval / 1n train) + unreadable (m)
        return self.n + (2 * self.n if self.eval_items else self.n) + self.m

    def _partner(self, lower: int) -> np.ndarray:
        e = (lower + 1) % 10
        pool = self.pools.get(e)
        if not pool:
            return self.grays[0]
        return self.grays[self.rng.choice(pool)]

    def __getitem__(self, idx: int):
        n = self.n
        if idx < n:
            s = self.samples[idx]
            g = self.grays[idx]
            if self.train:
                g = augment_gray(g, self.rng, max_shift_y=4.0)
            return to_tensor(g), ST_ALIGNED, int(s["label_int"]), -100
        if idx < n + (2 * n if self.eval_items else n):
            j = idx - n
            i = j % n
            lower = int(self.samples[i]["label_int"])
            g_d = self.grays[i]
            g_e = self._partner(lower)
            if self.eval_items:
                order = bool(j // n)
                g = synth_transition(g_d, g_e, None, split=0.5, order=order, jitter=False)
            else:
                g = synth_transition(g_d, g_e, self.rng)
                g = augment_gray(g, self.rng)
            return to_tensor(g), ST_TRANSITION, -100, lower
        k = idx - n - (2 * n if self.eval_items else n)
        k %= max(1, self.m)
        g = self.un_grays[k]
        if self.train:
            if self.rng.random() < 0.35:
                g = corrupt_unreadable(g, self.rng)
            else:
                g = augment_gray(g, self.rng, max_shift_y=4.0)
        return to_tensor(g), ST_UNREADABLE, -100, -100


class ValSlotDataset(MixedSlotDataset):
    """Deterministic aligned + 2 transitions/slot + unreadable validation set."""

    def __init__(self, samples: list[dict], unreadable: list[dict], seed: int = SEED):
        super().__init__(samples, unreadable, train=False, seed=seed, eval_items=True)


# -------------------------------------------------------------------- model
class SlotCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 96))
        # After four 2x pools a 48x40 crop is 3x2 spatial; keep the vertical
        # layout (top/bottom halves) instead of global pooling.
        feat = 96 * (CROP_H // 16) * (CROP_W // 16)
        self.drop = nn.Dropout(0.10)
        self.state_head = nn.Linear(feat, len(STATES))
        self.digit_head = nn.Linear(feat, num_classes)
        self.pair_head = nn.Linear(feat, num_classes)

    def forward(self, x):
        f = self.features(x).flatten(1)
        f = self.drop(f)
        return self.state_head(f), self.digit_head(f), self.pair_head(f)


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    st_cm = np.zeros((len(STATES), len(STATES)), dtype=np.int64)
    dg_cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    pr_cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    loss_sum, n = 0.0, 0
    aligned_scores: list[float] = []
    trans_scores: list[float] = []
    unread_scores: list[float] = []
    for x, st, dg, pr in loader:
        x, st, dg, pr = x.to(device), st.to(device), dg.to(device), pr.to(device)
        ls, ld, lp = model(x)
        l = F.cross_entropy(ls, st, reduction="sum")
        am = st == ST_ALIGNED
        tm = st == ST_TRANSITION
        if am.any():
            l = l + F.cross_entropy(ld[am], dg[am], reduction="sum")
            probs = torch.softmax(ld[am].float(), dim=1)
            aligned_scores.extend((probs[torch.arange(len(probs), device=device), dg[am]] * torch.softmax(ls[am].float(), dim=1)[:, ST_ALIGNED]).cpu().tolist())
        if tm.any():
            l = l + F.cross_entropy(lp[tm], pr[tm], reduction="sum")
            probs = torch.softmax(lp[tm].float(), dim=1)
            trans_scores.extend((probs[torch.arange(len(probs), device=device), pr[tm]] * torch.softmax(ls[tm].float(), dim=1)[:, ST_TRANSITION]).cpu().tolist())
        if (~(am | tm)).any():
            um = ~(am | tm)
            unread_scores.extend(torch.softmax(ls[um].float(), dim=1)[:, ST_UNREADABLE].cpu().tolist())
        loss_sum += float(l.item())
        n += len(st)
        for t, p in zip(st.cpu().numpy(), ls.argmax(1).cpu().numpy()):
            st_cm[int(t), int(p)] += 1
        if am.any():
            for t, p in zip(dg[am].cpu().numpy(), ld[am].argmax(1).cpu().numpy()):
                dg_cm[int(t), int(p)] += 1
        if tm.any():
            for t, p in zip(pr[tm].cpu().numpy(), lp[tm].argmax(1).cpu().numpy()):
                pr_cm[int(t), int(p)] += 1
    st_acc = float(np.trace(st_cm)) / max(1, int(st_cm.sum()))
    dg_acc = float(np.trace(dg_cm)) / max(1, int(dg_cm.sum()))
    pr_acc = float(np.trace(pr_cm)) / max(1, int(pr_cm.sum()))
    # End-to-end slot accuracy: state correct and (digit or pair) correct;
    # unreadable counts as correct when the state is unreadable.
    unread_ok = int(st_cm[ST_UNREADABLE, ST_UNREADABLE])
    aligned_total = int(am.sum().item()) if False else int(st_cm[ST_ALIGNED].sum())
    trans_total = int(st_cm[ST_TRANSITION].sum())
    unread_total = int(st_cm[ST_UNREADABLE].sum())
    joint = (int(np.trace(dg_cm)) + int(np.trace(pr_cm)) + unread_ok) / max(1, int(st_cm.sum()))
    return {
        "acc": float((st_acc + dg_acc + pr_acc) / 3.0),
        "state_acc": st_acc,
        "digit_acc": dg_acc,
        "pair_acc": pr_acc,
        "joint_acc": joint,
        "loss": loss_sum / max(1, n),
        "state_cm": st_cm,
        "digit_cm": dg_cm,
        "pair_cm": pr_cm,
        "aligned_total": aligned_total,
        "transition_total": trans_total,
        "unreadable_total": unread_total,
        "mean_aligned_conf": float(np.mean(aligned_scores)) if aligned_scores else 0.0,
        "mean_transition_conf": float(np.mean(trans_scores)) if trans_scores else 0.0,
        "mean_unreadable_conf": float(np.mean(unread_scores)) if unread_scores else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=34)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--val-frac", type=float, default=0.13)
    ap.add_argument("--min-grid-mean", type=float, default=0.80)
    ap.add_argument("--min-black-conf", type=float, default=0.90)
    ap.add_argument("--min-red-conf", type=float, default=0.93)
    ap.add_argument("--red-unanimous", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples, unreadable, stats = load_samples(args)
    log("mining stats:", stats, "kept:", len(samples), "unreadable:", len(unreadable))
    if not samples:
        raise SystemExit("no samples after filtering")
    by_class = collections.Counter(s["label_int"] for s in samples)
    by_slot = collections.Counter(s["slot_index"] for s in samples)
    by_src = collections.Counter(s["source"] for s in samples)
    log("by class:", dict(sorted(by_class.items())))
    log("by slot:", dict(sorted(by_slot.items())), "by source:", dict(sorted(by_src.items())))

    # Split by image file so no slot from an image leaks into validation.
    files = sorted({s["file"] for s in samples} | {s["file"] for s in unreadable})
    rng = random.Random(args.seed)
    rng.shuffle(files)
    n_val = max(1, int(round(len(files) * args.val_frac)))
    val_files = set(files[:n_val])
    train_s = [s for s in samples if s["file"] not in val_files]
    val_s = [s for s in samples if s["file"] in val_files]
    train_u = [s for s in unreadable if s["file"] not in val_files]
    val_u = [s for s in unreadable if s["file"] in val_files]
    log(f"train slots={len(train_s)} (unreadable {len(train_u)}), val slots={len(val_s)} (unreadable {len(val_u)}), device={device}")
    log("val sources:", dict(collections.Counter(s["source"] for s in val_s)))

    train_ds = MixedSlotDataset(train_s, train_u, True, seed=args.seed)
    train_eval_ds = MixedSlotDataset(train_s, train_u, False, seed=args.seed, eval_items=True)
    val_ds = ValSlotDataset(val_s, val_u, seed=args.seed)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    train_eval_dl = DataLoader(train_eval_ds, batch_size=256, shuffle=False, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
    model = SlotCNN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"model params: {n_params}; train items={len(train_ds)} val items={len(val_ds)}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(train_dl), pct_start=0.2, div_factor=10.0, final_div_factor=40.0)

    best_metric, best_state, best_ep = -1.0, None, 0
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, st, dg, pr in train_dl:
            x, st, dg, pr = x.to(device, non_blocking=True), st.to(device, non_blocking=True), dg.to(device, non_blocking=True), pr.to(device, non_blocking=True)
            ls, ld, lp = model(x)
            loss = F.cross_entropy(ls, st, label_smoothing=0.02)
            am = st == ST_ALIGNED
            tm = st == ST_TRANSITION
            if am.any():
                loss = loss + 0.5 * F.cross_entropy(ld[am], dg[am], label_smoothing=0.02)
            if tm.any():
                loss = loss + 0.8 * F.cross_entropy(lp[tm], pr[tm], label_smoothing=0.02)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.item()) * len(x)
            n += len(x)
        vm = evaluate(model, val_dl, device)
        history.append(
            {
                "epoch": ep,
                "train_loss": round(tot / max(1, n), 4),
                "val_loss": round(vm["loss"], 4),
                "val_state_acc": round(vm["state_acc"], 4),
                "val_digit_acc": round(vm["digit_acc"], 4),
                "val_pair_acc": round(vm["pair_acc"], 4),
                "val_joint_acc": round(vm["joint_acc"], 4),
            }
        )
        tag = ""
        # Selection balances aligned digit accuracy (clean wheels), transition
        # state/pair accuracy (rolling wheels) and unreadable detection.
        sel = 0.55 * vm["joint_acc"] + 0.45 * vm["pair_acc"]
        if sel > best_metric:
            best_metric = sel
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            tag = " *"
        log(
            f"epoch {ep:02d}/{args.epochs} loss={tot / max(1, n):.4f} val_state={vm['state_acc']:.4f} "
            f"val_digit={vm['digit_acc']:.4f} val_pair={vm['pair_acc']:.4f} joint={vm['joint_acc']:.4f}{tag}"
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.cpu().eval()
    tm = evaluate(model, train_eval_dl, torch.device("cpu"))
    vm = evaluate(model, val_dl, torch.device("cpu"))
    log(f"best epoch {best_ep}: train joint={tm['joint_acc']:.4f} state={tm['state_acc']:.4f} digit={tm['digit_acc']:.4f} pair={tm['pair_acc']:.4f}")
    log(f"val: joint={vm['joint_acc']:.4f} state={vm['state_acc']:.4f} digit={vm['digit_acc']:.4f} pair={vm['pair_acc']:.4f} "
        f"mean_aligned_conf={vm['mean_aligned_conf']:.4f} mean_transition_conf={vm['mean_transition_conf']:.4f}")

    # Per-source / per-slot digit diagnostics on aligned validation slots.
    source_ok: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    slot_ok: dict[int, list[int]] = collections.defaultdict(lambda: [0, 0])
    with torch.no_grad():
        n_val_aligned = len(val_ds)
        for i in range(0, n_val_aligned, 256):
            batch = [val_ds[j] for j in range(i, min(n_val_aligned, i + 256))]
            x = torch.stack([b[0] for b in batch])
            ls, ld, lp = model(x)
            sp = ls.argmax(1).numpy()
            dp = ld.argmax(1).numpy()
            pp = lp.argmax(1).numpy()
            for j, b in enumerate(batch):
                st, dg, pr = int(b[1]), int(b[2]), int(b[3])
                idx = i + j
                s = val_s[idx % len(val_s)]
                if st == ST_ALIGNED:
                    e = source_ok[s["source"]]
                    e[0] += int(sp[j] == ST_ALIGNED and dp[j] == dg)
                    e[1] += 1
                    e2 = slot_ok[s["slot_index"]]
                    e2[0] += int(sp[j] == ST_ALIGNED and dp[j] == dg)
                    e2[1] += 1
    source_acc = {k: round(v[0] / max(1, v[1]), 4) for k, v in source_ok.items()}
    slot_acc = {str(k): round(v[0] / max(1, v[1]), 4) for k, v in sorted(slot_ok.items())}
    log("val aligned-by-source:", source_acc, "by-slot:", slot_acc)

    # Optional temperature calibration for the state/pair heads (single scalar
    # per head fitted on the held-out validation logits).
    def fit_temperature(logits_list, labels_list, n_classes):
        if not logits_list:
            return 1.0
        lg = torch.tensor(np.concatenate(logits_list), dtype=torch.float32)
        lb = torch.tensor(np.concatenate(labels_list), dtype=torch.long)
        best_t, best_nll = 1.0, float("inf")
        for t in np.linspace(0.5, 2.5, 41):
            nll = float(F.cross_entropy(lg / float(t), lb).item())
            if nll < best_nll:
                best_nll, best_t = nll, float(t)
        return round(best_t, 4)

    st_logits, st_labels, pr_logits, pr_labels = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(val_ds), 256):
            batch = [val_ds[j] for j in range(i, min(len(val_ds), i + 256))]
            x = torch.stack([b[0] for b in batch])
            ls, ld, lp = model(x)
            st = np.array([int(b[1]) for b in batch])
            pr = np.array([int(b[3]) for b in batch])
            st_logits.append(ls.numpy()); st_labels.append(st)
            tm_mask = st == ST_TRANSITION
            if tm_mask.any():
                pr_logits.append(lp.numpy()[tm_mask]); pr_labels.append(pr[tm_mask])
    temp_state = fit_temperature(st_logits, st_labels, len(STATES))
    temp_pair = fit_temperature(pr_logits, pr_labels, NUM_CLASSES)
    log(f"calibration temperatures: state={temp_state} pair={temp_pair}")

    # Save checkpoint + export ONNX (dynamic batch, three heads).
    OUT_CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "arch": "SlotCNNv2",
            "crop_hw": [CROP_H, CROP_W],
            "states": list(STATES),
            "classes": list(range(10)),
            "pairs": [f"{d}->{(d + 1) % 10}" for d in range(10)],
            "temperature": {"state": temp_state, "pair": temp_pair, "digit": 1.0},
        },
        OUT_CKPT,
    )
    OUT_ONNX.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 1, CROP_H, CROP_W)
    torch.onnx.export(
        model,
        dummy,
        str(OUT_ONNX),
        input_names=["slot"],
        output_names=["state", "digit", "pair"],
        dynamic_axes={"slot": {0: "batch"}, "state": {0: "batch"}, "digit": {0: "batch"}, "pair": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    om = onnx.load(str(OUT_ONNX))
    onnx.checker.check_model(om)
    for key, val in (
        ("states", "aligned,transition,unreadable"),
        ("labels", "0,1,2,3,4,5,6,7,8,9"),
        ("pairs", ",".join(f"{d}->{(d + 1) % 10}" for d in range(10))),
        ("input_normalization", "gray/255; per-image (x-mean)/(std+0.06); clip[-4,4]"),
        ("outputs", "state:aligned-vs-transition-vs-unreadable; digit:aligned-digit; pair:lower-digit-d-of-transition-d-to-(d+1)%10"),
        ("temperature", f"state={temp_state},pair={temp_pair},digit=1.0"),
    ):
        meta = om.metadata_props.add()
        meta.key = key
        meta.value = val
    onnx.save(om, str(OUT_ONNX))

    metrics = {
        "model": str(OUT_ONNX.relative_to(ROOT)),
        "checkpoint": str(OUT_CKPT.relative_to(ROOT)),
        "input": {"name": "slot", "shape": ["batch", 1, CROP_H, CROP_W], "dtype": "float32"},
        "outputs": {"state": ["batch", 3], "digit": ["batch", 10], "pair": ["batch", 10]},
        "states": list(STATES),
        "temperature": {"state": temp_state, "pair": temp_pair, "digit": 1.0},
        "params": int(n_params),
        "onnx_bytes": int(OUT_ONNX.stat().st_size),
        "seed": args.seed,
        "filters": {
            "min_grid_mean": args.min_grid_mean,
            "min_black_conf": args.min_black_conf,
            "min_red_conf": args.min_red_conf,
            "red_unanimous": args.red_unanimous,
        },
        "mining_stats": stats,
        "label_counts": {str(k): int(v) for k, v in sorted(by_class.items())},
        "slot_counts": {str(k): int(v) for k, v in sorted(by_slot.items())},
        "source_counts": {str(k): int(v) for k, v in sorted(by_src.items())},
        "train_slots": len(train_s),
        "train_unreadable": len(train_u),
        "val_slots": len(val_s),
        "val_unreadable": len(val_u),
        "train_images": len(files) - n_val,
        "val_images": len(val_files),
        "transition_data": "synthetic mid-roll slots stitched from consecutive real digit slots (both vertical orders, seam 30-70%, phase shift, photometric jitter)",
        "unreadable_data": "mined slots without any valid single-digit OCR vote on well-aligned grids + synthetic blank/blur/low-contrast/occlusion/noise corruptions",
        "best_epoch": best_ep,
        "val_state_acc": round(vm["state_acc"], 4),
        "val_digit_acc": round(vm["digit_acc"], 4),
        "val_pair_acc": round(vm["pair_acc"], 4),
        "val_joint_acc": round(vm["joint_acc"], 4),
        "val_loss": round(vm["loss"], 4),
        "val_mean_aligned_conf": round(vm["mean_aligned_conf"], 4),
        "val_mean_transition_conf": round(vm["mean_transition_conf"], 4),
        "val_mean_unreadable_conf": round(vm["mean_unreadable_conf"], 4),
        "train_state_acc": round(tm["state_acc"], 4),
        "train_digit_acc": round(tm["digit_acc"], 4),
        "train_pair_acc": round(tm["pair_acc"], 4),
        "train_joint_acc": round(tm["joint_acc"], 4),
        "val_by_source": source_acc,
        "val_by_slot": slot_acc,
        "val_state_confusion_rows_true_cols_pred": vm["state_cm"].tolist(),
        "val_digit_confusion_rows_true_cols_pred": vm["digit_cm"].tolist(),
        "val_pair_confusion_rows_true_cols_pred": vm["pair_cm"].tolist(),
        "train_digit_confusion_rows_true_cols_pred": tm["digit_cm"].tolist(),
        "history": history,
        "note": (
            "Multi-head per-slot CNN: aligned digit vs. mid-roll transition vs. unreadable (state), the lower "
            "digit of a transition pair (pair). Real aligned slots are mined pseudo-labels; transitions and some "
            "unreadable cases are synthetic. Engine applies the lower-digit reading rule, carry consistency and "
            "the last-wheel-unreadable rule; calibrated thresholds live in configs/engine.yaml."
        ),
    }
    OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.write_text(json.dumps(metrics, indent=2))
    log(json.dumps({k: metrics[k] for k in ("params", "onnx_bytes", "temperature", "train_slots", "val_slots", "best_epoch", "train_joint_acc", "val_joint_acc", "val_state_acc", "val_digit_acc", "val_pair_acc", "val_by_source", "val_by_slot")}, indent=2))


if __name__ == "__main__":
    main()
