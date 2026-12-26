#!/usr/bin/env python3
"""Local review UI for engine ground truth: orientation + mechanical slots.

Stdlib only. Default port 8767 (separate from the OCR GT review server on
8766 and the detector label panel on 8765). Never touches data/labeling/ or
review.json.

Usage:
    .venv/bin/python scripts/review_engine_gt.py            # port 8767
    .venv/bin/python scripts/review_engine_gt.py --port 8767

Data files:
    data/gt/orientation_gt.json       112 v3 test images (agent visual labels)
    data/gt/orientation_hard_gt.json  hard pool: B-train upright prior + uncertain val
    data/gt/slot_gt.json              slot crops (scripts/make_slot_review.py)
    data/gt/slot_crops/*.png          slot crop images

Orientation labels: k = clockwise quarter-turns of the stored image relative
to upright (0/90/180/270).  Slot labels: '0'..'9' aligned digit, 'T:d' for a
transition d -> d+1 (e.g. T:3 means wheels between 3 and 4, read lower 3), or
'U' unreadable / free spinning.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
GT_DIR = ROOT / "data" / "gt"
V3_IMAGES = ROOT / "data" / "processed" / "gas_meter_det_v3" / "images"
ORI_TEST = GT_DIR / "orientation_gt.json"
ORI_HARD = GT_DIR / "orientation_hard_gt.json"
SLOT_FILE = GT_DIR / "slot_gt.json"
SLOT_CROPS = GT_DIR / "slot_crops"
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


class Store:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.ori_sets = {
            "test": ORI_TEST if ORI_TEST.exists() else None,
            "hard": ORI_HARD if ORI_HARD.exists() else None,
        }
        self.ori_docs: dict[str, dict[str, Any]] = {"test": {"images": {}}, "hard": {"images": {}}}
        for key, path in self.ori_sets.items():
            if path is not None:
                self.ori_docs[key] = json.loads(path.read_text())
        self.slot_doc: dict[str, Any] = {"items": []}
        if SLOT_FILE.exists():
            self.slot_doc = json.loads(SLOT_FILE.read_text())

    # ------------------------------------------------------------- orientation
    def orientation_payload(self) -> dict[str, Any]:
        with self.lock:
            items = []
            for key in ("test", "hard"):
                for f, v in sorted(self.ori_docs[key].get("images", {}).items()):
                    items.append({"set": key, "file": f, **v})
            return {
                "items": items,
                "sets": {k: len(self.ori_docs[k].get("images", {})) for k in ("test", "hard")},
                "reviewed": sum(1 for it in items if it.get("reviewed")),
                "human_reviewed": sum(1 for it in items if str(it.get("reviewer", "")).startswith("human")),
            }

    def save_orientation(self, which: str, file: str, k: int, reviewed: bool = True) -> dict[str, Any]:
        if which not in ("test", "hard"):
            raise ValueError("bad set")
        if int(k) not in (0, 1, 2, 3):
            raise ValueError("k must be 0..3")
        with self.lock:
            path = self.ori_sets.get(which)
            if path is None:
                raise KeyError("set missing")
            doc = self.ori_docs[which]
            if file not in doc.get("images", {}):
                raise KeyError("unknown file")
            item = doc["images"][file]
            item["k"] = int(k)
            item["reviewed"] = bool(reviewed)
            item["reviewer"] = "human_review_ui" if reviewed else item.get("reviewer", "")
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2))
            os.replace(tmp, path)
            return {"set": which, "file": file, **item}

    # ------------------------------------------------------------------- slots
    def slots_payload(self) -> dict[str, Any]:
        with self.lock:
            items = list(self.slot_doc.get("items", []))
            return {
                "items": items,
                "total": len(items),
                "reviewed": sum(1 for it in items if it.get("reviewed")),
                "human_reviewed": sum(1 for it in items if str(it.get("reviewer", "")).startswith("human")),
            }

    def save_slot(self, item_id: str, label: str) -> dict[str, Any]:
        label = str(label).strip()
        valid = label in [str(d) for d in range(10)] + ["U"] or (
            label.startswith("T:") and label[2:].isdigit() and 0 <= int(label[2:]) <= 9
        )
        if not valid:
            raise ValueError(f"invalid slot label: {label!r}")
        with self.lock:
            for item in self.slot_doc.get("items", []):
                if item["id"] == item_id:
                    item["label"] = label
                    item["reviewed"] = True
                    item["reviewer"] = "human_review_ui"
                    tmp = SLOT_FILE.with_suffix(".json.tmp")
                    tmp.write_text(json.dumps(self.slot_doc, ensure_ascii=False, indent=2))
                    os.replace(tmp, SLOT_FILE)
                    return item
        raise KeyError("unknown slot item")


def _safe_child(base: Path, rel: str) -> Path | None:
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        return None
    full = base / rel_path
    return full if full.is_file() else None


def make_handler(store: Store, ui_html: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "EngineGTReview/1.0"

        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def _serve_file(self, full: Path | None) -> None:
            if full is None:
                self._send(404, b"not found", "text/plain")
                return
            self._send(200, full.read_bytes(), MIME.get(full.suffix.lower(), "application/octet-stream"))

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                self._send(200, ui_html.encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/api/orientation":
                self._json(200, store.orientation_payload())
                return
            if path == "/api/slots":
                self._json(200, store.slots_payload())
                return
            if path.startswith("/oriimg/"):
                rest = unquote(path[len("/oriimg/"):])
                parts = rest.split("/", 1)
                if len(parts) != 2 or parts[0] not in ("test", "train", "val"):
                    self._send(403, b"forbidden", "text/plain")
                    return
                self._serve_file(_safe_child(V3_IMAGES / parts[0], parts[1]))
                return
            if path.startswith("/slotcrop/"):
                rel = unquote(path[len("/slotcrop/"):])
                self._serve_file(_safe_child(SLOT_CROPS, rel))
                return
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            parsed = urlparse(self.path)
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
                if parsed.path == "/api/orientation":
                    item = store.save_orientation(str(body["set"]), str(body["file"]), int(body["k"]), bool(body.get("reviewed", True)))
                    self._json(200, {"ok": True, "item": item})
                    return
                if parsed.path == "/api/slots":
                    item = store.save_slot(str(body["id"]), str(body["label"]))
                    self._json(200, {"ok": True, "item": item})
                    return
            except Exception as e:  # noqa: BLE001
                self._json(400, {"error": f"{type(e).__name__}: {e}"})
                return
            self._send(404, b"not found", "text/plain")

    return Handler


UI_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Engine GT review: orientation & slot labels</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; font-family: system-ui, sans-serif; background: #14171c; color: #e6e9ef; }
  header { position: sticky; top: 0; z-index: 5; background: #1c2028; padding: 8px 14px; display: flex; gap: 14px; align-items: center; flex-wrap: wrap; border-bottom: 1px solid #2c3340; }
  h1 { font-size: 15px; margin: 0; font-weight: 600; }
  button { background: #2a3240; color: #e6e9ef; border: 1px solid #3c4758; border-radius: 6px; padding: 6px 10px; cursor: pointer; font-size: 13px; }
  button:hover { background: #36445a; }
  button.active { background: #2f6fd0; border-color: #4a8ae6; }
  button.good { background: #1e6b3a; border-color: #2f9b57; }
  button.warn { background: #7a4b12; border-color: #b37421; }
  button.bad { background: #762626; border-color: #a63c3c; }
  select, input { background: #12151a; color: #e6e9ef; border: 1px solid #3c4758; border-radius: 6px; padding: 5px 8px; }
  main { display: grid; grid-template-columns: minmax(320px, 1fr) 380px; gap: 16px; padding: 14px; }
  .imgwrap { background: #0b0d10; border: 1px solid #2c3340; border-radius: 10px; display: flex; align-items: center; justify-content: center; min-height: 340px; max-height: 72vh; overflow: hidden; }
  .imgwrap img { max-width: 100%; max-height: 72vh; object-fit: contain; }
  .cropwrap { background: #0b0d10; border: 1px solid #2c3340; border-radius: 10px; padding: 18px; display: flex; gap: 22px; align-items: center; justify-content: center; }
  .cropwrap img { width: 220px; image-rendering: pixelated; border: 1px solid #333; }
  .panel { background: #1a1e25; border: 1px solid #2c3340; border-radius: 10px; padding: 12px; }
  .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-top: 8px; }
  .meta { color: #9aa6b8; font-size: 12px; white-space: pre-wrap; word-break: break-all; }
  .pill { display: inline-block; padding: 1px 7px; border-radius: 999px; font-size: 11px; margin-left: 6px; background: #2a3240; }
  .pill.human { background: #1e6b3a; }
  .pill.agent { background: #4d3f77; }
  .pill.none { background: #762626; }
  .kb { font-size: 11px; color: #8793a5; }
  .slotgrid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; margin-top: 10px; }
  .slotgrid button { padding: 9px 4px; font-size: 15px; }
  .bar { height: 4px; background: #2c3340; border-radius: 2px; flex: 1; min-width: 120px; overflow: hidden; }
  .bar > div { height: 100%; background: #2f6fd0; }
</style>
</head>
<body>
<header>
  <h1>Engine GT review</h1>
  <button id="tabOri" class="active">Orientation</button>
  <button id="tabSlot">Mechanical slots</button>
  <select id="oriFilter">
    <option value="todo">Unreviewed by human</option>
    <option value="all">All</option>
    <option value="test">Test set</option>
    <option value="hard">Hard pool</option>
    <option value="disagree">Model disagrees with label</option>
  </select>
  <span id="progress" class="meta"></span>
</header>
<main id="main"></main>
<script>
let tab = 'orientation';
let ori = {items: [], idx: 0};
let slots = {items: [], idx: 0};
const K_LABEL = ['0° upright', '90° CW', '180° upside-down', '270° CW'];
const ORI_CACHE = {};

function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === 'class') e.className = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const k of kids) e.append(k);
  return e;
}
async function post(path, body) {
  const r = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  const j = await r.json();
  if (!r.ok) { alert(j.error || 'error'); throw new Error(j.error || 'error'); }
  return j;
}
async function loadOri() {
  ori.all = await (await fetch('/api/orientation')).json();
  ori.items = ori.all.items;
  ori.idx = 0;
  renderOri();
}
async function loadSlots() {
  slots.all = await (await fetch('/api/slots')).json();
  slots.items = slots.all.items;
  slots.idx = 0;
  renderSlots();
}
function oriMatch(it, f) {
  const human = String(it.reviewer || '').startsWith('human');
  if (f === 'todo') return !human;
  if (f === 'all') return true;
  if (f === 'test') return it.set === 'test';
  if (f === 'hard') return it.set === 'hard';
  if (f === 'disagree') {
    const c = ORI_CACHE[it.set + '/' + it.file];
    return c !== undefined ? c.k !== it.k : false;
  }
  return true;
}
function renderOri() {
  const f = document.getElementById('oriFilter').value;
  ori.items = ori.all.items.filter(it => oriMatch(it, f));
  if (ori.idx >= ori.items.length) ori.idx = 0;
  document.getElementById('progress').textContent =
    `orientation: ${ori.all.reviewed}/${ori.all.items.length} reviewed, ${ori.all.human_reviewed} human | showing ${ori.items.length}`;
  const main = document.getElementById('main'); main.innerHTML = '';
  if (!ori.items.length) { main.append(el('div', {class: 'panel'}, 'Nothing to review.')); return; }
  const it = ori.items[ori.idx];
  const img = el('img', {src: `/oriimg/${it.set === 'test' ? 'test' : it.split}/${encodeURIComponent(it.file)}`});
  const wrap = el('div', {class: 'imgwrap'}, img);
  main.append(wrap);
  const reviewer = String(it.reviewer || '');
  const pill = el('span', {class: 'pill ' + (reviewer.startsWith('human') ? 'human' : it.reviewed ? 'agent' : 'none')},
    reviewer.startsWith('human') ? 'human confirmed' : it.reviewed ? 'agent label' : 'unreviewed');
  const info = el('div', {class: 'meta'},
    `${it.set} · ${it.split || ''} · ${it.idx + 1}/${ori.items.length}\n${it.file}`, pill);
  const panel = el('div', {class: 'panel'}, info);
  for (let k = 0; k < 4; k++) {
    panel.append(el('div', {class: 'row'},
      el('button', {class: (it.k === k ? 'active good' : ''), onclick: async () => {
        const res = await post('/api/orientation', {set: it.set, file: it.file, k, reviewed: true});
        Object.assign(it, res.item); nextOri();
      }}, `${k * 90}° — ${K_LABEL[k]} (k=${k})`)));
  }
  panel.append(el('div', {class: 'row'},
    el('button', {class: 'warn', onclick: async () => {
      const res = await post('/api/orientation', {set: it.set, file: it.file, k: it.k, reviewed: false});
      Object.assign(it, res.item); renderOri();
    }}, 'Unconfirm (needs review)')));
  panel.append(el('div', {class: 'row'},
    el('button', {onclick: () => { ori.idx = Math.max(0, ori.idx - 1); renderOri(); }}, '← Prev'),
    el('button', {onclick: () => nextOri()}, 'Skip →')));
  panel.append(el('div', {class: 'meta'},
    `\nauto: k=${it.k} (${it.k * 90}°)${it.auto_text ? ' · ocr=' + it.auto_text + ' @ ' + it.auto_conf : ''}` +
    `\nkeys: 0/1/2/3 label k=0..3 · ← → navigate · u unconfirm`));
  main.append(panel);
}
function nextOri() {
  ori.idx = (ori.idx + 1) % Math.max(1, ori.items.length);
  renderOri();
}
function slotLabelText(l) {
  if (l === 'U') return 'unreadable / free-spinning';
  if (String(l).startsWith('T:')) { const d = +l.slice(2); return `transition ${d}→${(d + 1) % 10} (read lower ${d})`; }
  return `aligned digit ${l}`;
}
function renderSlots() {
  const f = document.getElementById('slotFilter').value;
  slots.items = slots.all.items.filter(it => f === 'all' ? true : f === 'todo' ? !String(it.reviewer || '').startsWith('human') : true);
  if (slots.idx >= slots.items.length) slots.idx = 0;
  document.getElementById('progress').textContent =
    `slots: ${slots.all.reviewed}/${slots.all.total} reviewed, ${slots.all.human_reviewed} human`;
  const main = document.getElementById('main'); main.innerHTML = '';
  if (!slots.items.length) { main.append(el('div', {class: 'panel'}, 'No slot items yet. Run scripts/make_slot_review.py.')); return; }
  const it = slots.items[slots.idx];
  const img = el('img', {src: `/slotcrop/${encodeURIComponent(it.crop)}`});
  const wrap = el('div', {class: 'cropwrap'}, img);
  const panel = el('div', {class: 'panel'});
  const reviewer = String(it.reviewer || '');
  const pill = el('span', {class: 'pill ' + (reviewer.startsWith('human') ? 'human' : it.reviewed ? 'agent' : 'none')},
    reviewer.startsWith('human') ? 'human confirmed' : it.reviewed ? 'agent label' : 'unreviewed');
  panel.append(el('div', {class: 'meta'},
    `${it.id} · slot ${it.slot_index} · ${it.file}\nengine: state=${it.engine.state} resolved=${it.engine.resolved} digit=${it.engine.digit} ` +
    `conf=${it.engine.conf} pair_conf=${it.engine.pair_conf}\ncurrent label: ${it.label || '(none)'} — ${it.label ? slotLabelText(it.label) : 'unlabeled'}`, pill));
  const grid = el('div', {class: 'slotgrid'});
  for (let d = 0; d < 10; d++) {
    grid.append(el('button', {class: it.label === String(d) ? 'active good' : '', onclick: async () => {
      await saveSlot(it, String(d));
    }}, String(d)));
  }
  panel.append(grid);
  const grid2 = el('div', {class: 'slotgrid'});
  for (let d = 0; d < 10; d++) {
    const lab = 'T:' + d;
    grid2.append(el('button', {class: it.label === lab ? 'active warn' : '', title: `transition ${d}→${(d + 1) % 10}`, onclick: async () => {
      await saveSlot(it, lab);
    }}, `${d}→${(d + 1) % 10}`));
  }
  panel.append(el('div', {class: 'meta'}, 'transition buttons (publishes lower digit):'), grid2);
  panel.append(el('div', {class: 'row'},
    el('button', {class: it.label === 'U' ? 'active bad' : '', onclick: async () => { await saveSlot(it, 'U'); }}, 'U — unreadable / rolling'),
    el('button', {onclick: () => { slots.idx = Math.max(0, slots.idx - 1); renderSlots(); }}, '← Prev'),
    el('button', {onclick: () => { slots.idx = (slots.idx + 1) % Math.max(1, slots.items.length); renderSlots(); }}, 'Skip →')));
  panel.append(el('div', {class: 'meta'}, '\nkeys: 0-9 aligned · Shift+0-9 transition d→d+1 · u unreadable · ← → navigate'));
  main.append(wrap); main.append(panel);
}
async function saveSlot(it, lab) {
  const res = await post('/api/slots', {id: it.id, label: lab});
  Object.assign(it, res.item);
  slots.idx = (slots.idx + 1) % Math.max(1, slots.items.length);
  renderSlots();
}
function showTab(t) {
  tab = t;
  document.getElementById('tabOri').className = t === 'orientation' ? 'active' : '';
  document.getElementById('tabSlot').className = t === 'slots' ? 'active' : '';
  document.getElementById('oriFilter').style.display = t === 'orientation' ? '' : 'none';
  let sf = document.getElementById('slotFilter');
  if (t === 'slots' && !sf) {
    sf = el('select', {id: 'slotFilter'}, el('option', {value: 'todo'}, 'Unreviewed by human'), el('option', {value: 'all'}, 'All'));
    sf.addEventListener('change', renderSlots);
    document.getElementById('oriFilter').after(sf);
  }
  if (sf) sf.style.display = t === 'slots' ? '' : 'none';
  if (t === 'orientation') renderOri(); else renderSlots();
}
document.getElementById('tabOri').addEventListener('click', () => showTab('orientation'));
document.getElementById('tabSlot').addEventListener('click', () => showTab('slots'));
document.getElementById('oriFilter').addEventListener('change', renderOri);
document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
  if (tab === 'orientation') {
    if (['0','1','2','3'].includes(e.key) && ori.items.length) {
      const it = ori.items[ori.idx];
      post('/api/orientation', {set: it.set, file: it.file, k: +e.key, reviewed: true}).then(res => { Object.assign(it, res.item); nextOri(); });
      e.preventDefault();
    } else if (e.key === 'ArrowRight') nextOri();
    else if (e.key === 'ArrowLeft') { ori.idx = Math.max(0, ori.idx - 1); renderOri(); }
    else if (e.key === 'u' && ori.items.length) {
      const it = ori.items[ori.idx];
      post('/api/orientation', {set: it.set, file: it.file, k: it.k, reviewed: false}).then(res => { Object.assign(it, res.item); renderOri(); });
    }
  } else if (slots.items.length) {
    const it = slots.items[slots.idx];
    if (/^[0-9]$/.test(e.key)) { saveSlot(it, e.shiftKey ? 'T:' + e.key : e.key); e.preventDefault(); }
    else if (e.key === 'u' || e.key === 'U') saveSlot(it, 'U');
    else if (e.key === 'ArrowRight') { slots.idx = (slots.idx + 1) % slots.items.length; renderSlots(); }
    else if (e.key === 'ArrowLeft') { slots.idx = Math.max(0, slots.idx - 1); renderSlots(); }
  }
});
loadOri();
loadSlots();
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Engine GT orientation/slot review UI (stdlib, port 8767)")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    store = Store()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(store, UI_HTML))
    print(f"Engine GT review UI: http://{args.host}:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
