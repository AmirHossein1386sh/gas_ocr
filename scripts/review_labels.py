#!/usr/bin/env python3
"""Local human-review tool for detector pre-labels (stdlib only, no dependencies).

Usage:
    python scripts/review_labels.py --port 8000

Open http://127.0.0.1:8000 in a browser. The panel shows every dataset that has a
`prelabels.json` under data/labeling/ (source B + the extra `example/` photos) and
lets you switch between them. Edits are saved atomically to each dataset's
`review.json` after every change.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


class Dataset:
    def __init__(self, ds_id: str, label_dir: Path, default_data_dir: Path) -> None:
        self.id = ds_id
        self.label_dir = label_dir
        self.prelabels = json.loads((label_dir / "prelabels.json").read_text())
        self.images = {x["file"]: x for x in self.prelabels["images"]}
        self.review_path = label_dir / "review.json"
        self.lock = threading.Lock()
        image_root = self.prelabels.get("image_root")
        if image_root:
            root = Path(image_root)
            self.image_root = root if root.is_absolute() else ROOT / root
        else:
            self.image_root = default_data_dir
        self.layout = self.prelabels.get("image_layout", "split")
        self.label = self.prelabels.get("dataset_label") or ds_id
        if self.review_path.exists():
            try:
                self.review = json.loads(self.review_path.read_text())
            except Exception:
                self.review = {}
        else:
            self.review = {}

    def image_path(self, file: str) -> Path | None:
        info = self.images.get(file)
        if info is None:
            return None
        if self.layout == "flat":
            return self.image_root / file
        return self.image_root / "images" / info["split"] / file

    def save(self, file: str, status: str, boxes: list) -> None:
        with self.lock:
            self.review[file] = {
                "status": status,
                "boxes": boxes,
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            tmp = self.review_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.review, indent=1))
            os.replace(tmp, self.review_path)

    def counts(self) -> dict:
        c = {"approved": 0, "corrected": 0, "edited": 0}
        for r in self.review.values():
            s = r.get("status", "edited")
            c[s] = c.get(s, 0) + 1
        return c

    def reviewed(self) -> int:
        return sum(1 for r in self.review.values() if r.get("status") in ("approved", "corrected"))

    def summary(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "total": len(self.images),
            "reviewed": self.reviewed(),
            "counts": self.counts(),
        }


def make_handler(datasets: dict[str, Dataset], default_id: str, ui_html: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "LabelReview/2.0"

        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str, cache: bool = False) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if not cache:
                self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json; charset=utf-8")

        def _dataset(self, qs: dict) -> Dataset | None:
            ds = (qs.get("ds") or [default_id])[0]
            return datasets.get(ds)

        def do_GET(self):
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            qs = parse_qs(parsed.query)
            if path in ("/", "/index.html"):
                self._send(200, ui_html.encode(), "text/html; charset=utf-8")
            elif path == "/api/state":
                ds = self._dataset(qs)
                if ds is None:
                    self._json(404, {"error": "unknown dataset"})
                    return
                with ds.lock:
                    payload = {
                        "dataset": ds.id,
                        "datasets": [d.summary() for d in datasets.values()],
                        "prelabels": ds.prelabels,
                        "review": ds.review,
                        "counts": ds.counts(),
                    }
                self._json(200, payload)
            elif path.startswith("/img/"):
                ds = self._dataset(qs)
                if ds is None:
                    self._json(404, {"error": "unknown dataset"})
                    return
                file = path[len("/img/"):]
                img_path = ds.image_path(file)
                if img_path is None:
                    self._json(404, {"error": "unknown image"})
                    return
                if not img_path.exists():
                    self._json(404, {"error": "missing file"})
                    return
                ctype = MIME.get(img_path.suffix.lower(), "application/octet-stream")
                self._send(200, img_path.read_bytes(), ctype, cache=True)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            path = unquote(urlparse(self.path).path)
            if path != "/api/save":
                self._json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                ds = datasets.get(data.get("ds", default_id))
                if ds is None:
                    raise ValueError("unknown dataset")
                file = data["file"]
                status = data["status"]
                boxes = data["boxes"]
                if file not in ds.images:
                    raise ValueError("unknown file")
                if status not in ("approved", "corrected", "edited"):
                    raise ValueError("bad status")
                clean = []
                for b in boxes:
                    if len(b) != 5:
                        raise ValueError("bad box")
                    cls = int(b[0])
                    if cls not in (0, 1):
                        raise ValueError("bad class")
                    x1, y1, x2, y2 = (float(v) for v in b[1:])
                    x1, x2 = sorted((min(1.0, max(0.0, x1)), min(1.0, max(0.0, x2))))
                    y1, y2 = sorted((min(1.0, max(0.0, y1)), min(1.0, max(0.0, y2))))
                    if x2 - x1 < 1e-4 or y2 - y1 < 1e-4:
                        continue
                    clean.append([cls, round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)])
                clean.sort(key=lambda b: (b[0], b[1], b[2]))
            except Exception as e:
                self._json(400, {"error": str(e)})
                return
            ds.save(file, status, clean)
            self._json(200, {
                "ok": True,
                "counts": ds.counts(),
                "saved": ds.review[file],
                "dataset": ds.id,
                "datasets": [d.summary() for d in datasets.values()],
            })

    return Handler


def discover_datasets(primary_id: str, label_dir: Path, data_dir: Path) -> dict[str, Dataset]:
    """Primary dataset first, then any sibling folder under data/labeling with prelabels.json."""
    found: list[tuple[str, Path]] = [(primary_id, label_dir)]
    parent = label_dir.parent
    if parent.exists():
        taken = {label_dir.resolve()}
        for d in sorted(parent.iterdir()):
            if not d.is_dir() or d.resolve() in taken:
                continue
            if (d / "prelabels.json").exists():
                found.append((d.name, d))
    datasets: dict[str, Dataset] = {}
    for ds_id, path in found:
        datasets[ds_id] = Dataset(ds_id, path, data_dir)
    return datasets


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--label-dir", default="data/labeling/B")
    p.add_argument("--data-dir", default="data/processed/gas_meter_det")
    p.add_argument("--ui", default=str(Path(__file__).with_name("review_ui.html")))
    args = p.parse_args()

    label_dir = (ROOT / args.label_dir).resolve()
    data_dir = (ROOT / args.data_dir).resolve()
    if not (label_dir / "prelabels.json").exists():
        raise SystemExit(f"prelabels.json not found in {label_dir}; run the prelabel script first")
    datasets = discover_datasets("B", label_dir, data_dir)
    default_id = next(iter(datasets))
    ui_html = Path(args.ui).read_text()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(datasets, default_id, ui_html))
    print(f"Review UI: http://{args.host}:{args.port}")
    for d in datasets.values():
        print(f"  dataset {d.id:8s}: {len(d.images):4d} images, {d.reviewed():4d} reviewed -> {d.review_path}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
