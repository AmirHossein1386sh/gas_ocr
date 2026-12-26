#!/usr/bin/env python3
"""Local human-review UI for OCR ground truth (stdlib only, port 8766).

Usage:
    .venv/bin/python scripts/review_ocr_gt.py
    .venv/bin/python scripts/review_ocr_gt.py --port 8766

Open http://127.0.0.1:8766 . The page loads data/gt/ocr_gt.json (created by
scripts/make_ocr_gt.py) and shows each test image with the engine's display
and serial crops, auto labels and candidates. Confirm or correct each field;
changes are saved atomically to the same JSON file after every action.

This is separate from the detector label review panel (scripts/review_labels.py,
port 8765) and never touches data/labeling/ or review.json.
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
GT_DIR = ROOT / "data" / "gt"
GT_FILE = GT_DIR / "ocr_gt.json"
V3_IMAGES = ROOT / "data" / "processed" / "gas_meter_det_v3" / "images" / "test"
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.data = json.loads(path.read_text())

    @property
    def images(self) -> dict:
        return self.data["images"]

    def save_field(self, file: str, field: str, patch: dict) -> dict:
        if field not in ("display", "serial"):
            raise ValueError("bad field")
        with self.lock:
            item = self.images[file]
            sec = item.setdefault(field, {})
            for k in ("user", "user_unreadable", "user_absent", "confirmed"):
                if k in patch:
                    sec[k] = patch[k]
            # Confirm locks the field; any edit un-confirms it.
            if patch.get("confirmed") is True:
                sec["confirmed"] = True
            elif patch.get("confirmed") is False:
                sec["confirmed"] = False
            item["reviewed"] = bool(
                self.images[file].get("display", {}).get("confirmed") and self.images[file].get("serial", {}).get("confirmed")
            )
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2))
            os.replace(tmp, self.path)
            return item


def make_handler(store: Store, ui_html: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "OCRReview/1.0"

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

        def _file_from_fs(self, base: Path) -> None:
            rel = unquote(urlparse(self.path).path[len("/fs/"):])
            rel_path = Path(rel)
            # Lexical traversal check only: individual test images are symlinks
            # into example/, so resolving the final path would reject them.
            if rel_path.is_absolute() or ".." in rel_path.parts:
                self._send(403, b"forbidden", "text/plain")
                return
            full = base / rel_path
            if not full.is_file():
                self._send(404, b"not found", "text/plain")
                return
            self._send(200, full.read_bytes(), MIME.get(full.suffix.lower(), "application/octet-stream"))

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send(200, ui_html.encode("utf-8"), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/gt":
                self._json(200, store.data)
                return
            if parsed.path.startswith("/gt/"):
                self.path = parsed.path.replace("/gt/", "/fs/", 1)
                self._file_from_fs(GT_DIR)
                return
            if parsed.path.startswith("/img/"):
                self.path = parsed.path.replace("/img/", "/fs/", 1)
                self._file_from_fs(V3_IMAGES)
                return
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != "/api/save":
                self._send(404, b"not found", "text/plain")
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                item = store.save_field(str(body["file"]), str(body["field"]), dict(body.get("patch", {})))
            except Exception as e:  # noqa: BLE001
                self._json(400, {"error": f"{type(e).__name__}: {e}"})
                return
            self._json(200, {"ok": True, "item": item})

    return Handler


UI_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Gas meter OCR GT review</title>
<style>
  :root { --bg:#f5f6f8; --card:#fff; --line:#d8dce3; --ok:#137333; --warn:#b06000; --bad:#b3261e; --muted:#667085; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background:var(--bg); color:#1b1f24; }
  header { position:sticky; top:0; z-index:5; background:#1b1f24; color:#fff; padding:10px 16px; display:flex; gap:14px; align-items:center; flex-wrap:wrap; }
  header h1 { font-size:16px; margin:0 10px 0 0; }
  .pill { background:#333a44; padding:3px 9px; border-radius:999px; font-size:13px; }
  .pill.ok { background:#0f5132; } .pill.warn { background:#7a4b00; } .pill.bad { background:#8c1d18; }
  main { max-width:1280px; margin:0 auto; padding:14px; display:grid; grid-template-columns: 1fr 1fr; gap:14px; }
  @media (max-width:980px) { main { grid-template-columns: 1fr; } }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px; }
  .full { grid-column:1 / -1; display:grid; grid-template-columns: minmax(0,1.15fr) minmax(0,1fr); gap:14px; align-items:start; }
  @media (max-width:980px) { .full { grid-template-columns: 1fr; } }
  .full img { width:100%; max-height:420px; object-fit:contain; background:#111; border-radius:8px; cursor:zoom-in; }
  .full img.zoom { max-height:none; cursor:zoom-out; }
  .cropbox img { width:100%; max-height:170px; object-fit:contain; background:#111; border-radius:8px; margin-bottom:8px; }
  .meta { font-size:12.5px; color:var(--muted); line-height:1.55; }
  .meta b { color:#1b1f24; font-weight:600; }
  h2 { font-size:15px; margin:0 0 8px; display:flex; justify-content:space-between; align-items:center; gap:8px; }
  input[type=text] { width:100%; font-size:20px; font-family: ui-monospace, Menlo, Consolas, monospace; letter-spacing:1px; padding:8px 10px; border:1px solid var(--line); border-radius:8px; margin:6px 0; }
  input[type=text].bad { border-color:#d93025; background:#fff4f2; }
  .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin:6px 0; }
  button { font:inherit; padding:6px 11px; border-radius:8px; border:1px solid var(--line); background:#fff; cursor:pointer; }
  button:hover { background:#eef1f5; }
  button.primary { background:#1a73e8; border-color:#1a73e8; color:#fff; }
  button.primary:hover { background:#1662c4; }
  button.danger { color:var(--bad); }
  button:disabled { opacity:.45; cursor:default; }
  .tag { font-size:12px; padding:2px 7px; border-radius:6px; border:1px solid var(--line); }
  .tag.ok { color:var(--ok); border-color:#a6d8b5; background:#eefaf1; }
  .tag.warn { color:var(--warn); border-color:#e8c88a; background:#fff8ec; }
  .tag.bad { color:var(--bad); border-color:#f2b8b5; background:#fff1f0; }
  .cands { font-size:12.5px; color:#344054; background:#f7f8fa; border:1px solid var(--line); border-radius:8px; padding:7px 9px; margin-top:6px; word-break:break-all; }
  .nav { display:flex; gap:8px; align-items:center; }
  select { padding:6px 8px; border-radius:8px; border:1px solid var(--line); background:#fff; }
  .toast { position:fixed; bottom:16px; right:16px; background:#1b1f24; color:#fff; padding:8px 13px; border-radius:8px; opacity:0; transition:opacity .2s; pointer-events:none; }
  .toast.show { opacity:.94; }
</style>
</head>
<body>
<header>
  <h1>OCR GT review</h1>
  <span class="pill" id="progress">-</span>
  <div class="nav">
    <select id="filter">
      <option value="unreviewed">Unreviewed</option>
      <option value="all">All</option>
      <option value="calibration">Calibration split</option>
      <option value="holdout">Holdout split</option>
      <option value="uncertain">Auto not accepted</option>
      <option value="reviewed">Reviewed</option>
    </select>
    <button id="prev">← Prev</button>
    <button id="next">Next →</button>
    <span id="pos" class="pill">-</span>
  </div>
  <span class="meta" style="color:#cbd5e1">display = 7–8 digits; serial = printed digits; "?" unreadable; serial absent optional</span>
</header>
<main>
  <div class="card full">
    <div><img id="fullimg" alt="full image"></div>
    <div>
      <div class="meta" id="meta"></div>
      <div class="row" style="margin-top:8px">
        <button id="mark_unreadable_all" class="danger">Mark display/auto as ?</button>
      </div>
      <div class="cands" id="dbg"></div>
    </div>
  </div>

  <div class="card">
    <h2>Display window <span id="disp_state"></span></h2>
    <div class="cropbox"><img id="dispcrop" alt="display crop"></div>
    <div class="meta" id="dispinfo"></div>
    <input type="text" id="disp_input" placeholder="7–8 digits or ?" inputmode="numeric" autocomplete="off">
    <div class="row">
      <button id="disp_auto" title="Use engine auto label">Use auto</button>
      <button id="disp_unreadable" class="danger">Unreadable (?)</button>
      <button id="disp_confirm" class="primary">Confirm display (Enter)</button>
    </div>
  </div>

  <div class="card">
    <h2>Printed serial <span id="ser_state"></span></h2>
    <div class="cropbox"><img id="sercrop" alt="serial crop"></div>
    <div class="meta" id="serinfo"></div>
    <input type="text" id="ser_input" placeholder="serial digits, empty = absent, ? = unreadable" autocomplete="off">
    <div class="row">
      <button id="ser_auto" title="Use engine auto label">Use auto</button>
      <button id="ser_absent">Absent</button>
      <button id="ser_unreadable" class="danger">Unreadable (?)</button>
      <button id="ser_confirm" class="primary">Confirm serial (Shift+Enter)</button>
    </div>
  </div>
</main>
<div class="toast" id="toast"></div>
<script>
const $ = id => document.getElementById(id);
let GT = null, order = [], cur = 0;

function toast(msg) { const t = $('toast'); t.textContent = msg; t.classList.add('show'); setTimeout(() => t.classList.remove('show'), 1400); }
function esc(s) { return String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
function digitsOnly(s) { return String(s ?? '').replace(/\D+/g, ''); }
function statusTag(s, extra) {
  if (s === 'ok') return '<span class="tag ok">' + esc(extra || 'ok') + '</span>';
  if (s === 'low_confidence' || s === 'missing') return '<span class="tag warn">' + esc(extra || s) + '</span>';
  return '<span class="tag bad">' + esc(extra || s) + '</span>';
}
function dispConfirmed(it) { return !!(it.display || {}).confirmed; }
function serConfirmed(it) { return !!(it.serial || {}).confirmed; }
function pendingItems() {
  return order.map(f => GT.images[f]).filter(it => !(dispConfirmed(it) && serConfirmed(it)));
}
function buildOrder() {
  const mode = $('filter').value;
  let files = Object.keys(GT.images);
  const filtered = files.filter(f => {
    const it = GT.images[f];
    if (mode === 'unreviewed') return !(dispConfirmed(it) && serConfirmed(it));
    if (mode === 'reviewed') return dispConfirmed(it) && serConfirmed(it);
    if (mode === 'calibration' || mode === 'holdout') return it.split === mode;
    if (mode === 'uncertain') return !(it.display || {}).engine_accepted || !(it.serial || {}).engine_accepted;
    return true;
  });
  // Put images needing attention first (auto not accepted), keep split ordering stable.
  filtered.sort((a, b) => {
    const ia = GT.images[a], ib = GT.images[b];
    const pa = (ia.display.engine_accepted ? 1 : 0) + (ia.serial.engine_accepted ? 1 : 0);
    const pb = (ib.display.engine_accepted ? 1 : 0) + (ib.serial.engine_accepted ? 1 : 0);
    return pa - pb;
  });
  order = filtered;
  cur = 0;
  render();
}
function updateProgress() {
  const all = Object.keys(GT.images).map(f => GT.images[f]);
  const rev = all.filter(it => dispConfirmed(it) && serConfirmed(it)).length;
  const unc = all.filter(it => !(it.display || {}).engine_accepted || !(it.serial || {}).engine_accepted).length;
  $('progress').textContent = 'reviewed ' + rev + ' / ' + all.length + '  ·  auto not accepted ' + unc;
}
function render() {
  updateProgress();
  if (!order.length) {
    $('fullimg').removeAttribute('src'); $('dispcrop').removeAttribute('src'); $('sercrop').removeAttribute('src');
    $('meta').textContent = 'No images match this filter.';
    $('dispinfo').textContent = ''; $('serinfo').textContent = '';
    $('pos').textContent = '0 / 0'; return;
  }
  if (cur < 0) cur = 0; if (cur >= order.length) cur = order.length - 1;
  const f = order[cur], it = GT.images[f];
  $('pos').textContent = (cur + 1) + ' / ' + order.length;
  $('fullimg').classList.remove('zoom');
  $('fullimg').src = '/img/' + encodeURIComponent(f);
  $('dispcrop').src = '/gt/' + encodeURIComponent(it.files.display_crop);
  $('sercrop').src = '/gt/' + encodeURIComponent(it.files.serial_crop);
  const e = it.engine || {};
  $('meta').innerHTML =
    '<div><b>' + esc(f) + '</b></div>' +
    '<div>split: <b>' + esc(it.split) + '</b> · source: <b>' + esc(it.source) + '</b> · engine: ' + statusTag(e.status) + ' · orientation: ' + esc(e.orientation_applied) + '° (conf ' + esc((e.orientation_conf || 0).toFixed ? e.orientation_conf.toFixed(3) : e.orientation_conf) + ')</div>' +
    '<div>warnings: ' + esc((e.warnings || []).join(', ') || '—') + '</div>' +
    '<div>quality flags: ' + esc((e.quality_flags || []).join(', ') || '—') + ' · total ' + esc((e.timings_ms || {}).total ?? '?') + ' ms</div>';
  $('dbg').innerHTML =
    'display candidates: ' + (it.display.candidates || []).map(esc).join(' · ') + '<br>' +
    'serial candidates: ' + (it.serial.candidates || []).map(esc).join(' · ');

  // ---- display field ----
  const d = it.display;
  $('disp_state').innerHTML = (dispConfirmed(it) ? '<span class="tag ok">confirmed</span>' : '<span class="tag warn">pending</span>') + ' ' + statusTag(d.engine_status, 'auto: ' + d.engine_status) ;
  $('dispinfo').innerHTML =
    'auto: <b>' + esc(d.auto || '—') + '</b> · engine digits: <b>' + esc(d.engine_digits || '—') + '</b> → ' + esc(d.engine_value || '—') +
    '<br>method: ' + esc(d.method || '—') + ' · conf: ' + esc(d.engine_conf) + (d.engine_accepted ? ' · accepted' : ' · not accepted') +
    '<br>filters: ' + esc((d.filters || []).join(', ') || '—');
  $('disp_input').value = d.user_unreadable ? '?' : (d.user ?? d.auto ?? '');
  $('disp_input').classList.remove('bad');
  $('disp_confirm').textContent = d.confirmed ? 'Confirm display (re-confirm)' : 'Confirm display (Enter)';
  $('disp_confirm').classList.toggle('primary', !d.confirmed);

  // ---- serial field ----
  const s = it.serial;
  $('ser_state').innerHTML = (serConfirmed(it) ? '<span class="tag ok">confirmed</span>' : '<span class="tag warn">pending</span>') + ' ' + statusTag(s.engine_status, 'auto: ' + s.engine_status);
  $('serinfo').innerHTML =
    'auto: <b>' + esc(s.auto || '—') + '</b> · engine text: <b>' + esc(s.engine_text || '—') + '</b>' +
    '<br>method: ' + esc(s.method || '—') + ' · conf: ' + esc(s.engine_conf) + (s.engine_accepted ? ' · accepted' : ' · not accepted') +
    '<br>filters: ' + esc((s.filters || []).join(', ') || '—');
  $('ser_input').value = s.user_unreadable ? '?' : (s.user_absent ? '' : (s.user ?? s.auto ?? ''));
  $('ser_input').classList.remove('bad');
  $('ser_confirm').textContent = s.confirmed ? 'Confirm serial (re-confirm)' : 'Confirm serial (Shift+Enter)';
  $('ser_confirm').classList.toggle('primary', !s.confirmed);
}
async function save(field, patch) {
  const f = order[cur];
  const res = await fetch('/api/save', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ file: f, field, patch }) });
  const j = await res.json();
  if (!res.ok) { toast('save failed: ' + (j.error || res.status)); return false; }
  GT.images[f] = j.item;
  return true;
}
function nextPendingAfter(field) {
  // Move on to the next image when the other field is already confirmed; otherwise stay.
  const f = order[cur], it = GT.images[f];
  const both = dispConfirmed(it) && serConfirmed(it);
  if (!both) {
    // If the current field was confirmed and the other is pending, move cursor to other input.
    if (field === 'display' && !serConfirmed(it)) $('ser_input').focus();
    if (field === 'serial' && !dispConfirmed(it)) $('disp_input').focus();
    return;
  }
  const mode = $('filter').value;
  if (mode === 'unreviewed') {
    if (cur < order.length - 1) { order.splice(cur, 1); }
    else { order.splice(cur, 1); if (cur >= order.length) cur = order.length - 1; }
    if (!order.length) { buildOrder(); return; }
    render();
  } else {
    if (cur < order.length - 1) { cur++; render(); }
  }
}
async function actDisplay(kind) {
  const inp = $('disp_input');
  let patch;
  if (kind === 'auto') patch = { user: null, user_unreadable: false, confirmed: false };
  else if (kind === 'unreadable') patch = { user: '?', user_unreadable: true, confirmed: false };
  else {
    let v = inp.value.trim();
    if (v === '?') patch = { user: '?', user_unreadable: true, confirmed: true };
    else {
      const dg = digitsOnly(v);
      if (!(dg.length >= 7 && dg.length <= 8)) { inp.classList.add('bad'); toast('display must be 7–8 digits or ?'); return; }
      patch = { user: dg, user_unreadable: false, confirmed: true };
    }
  }
  if (await save('display', patch)) { render(); if (kind === 'confirm') nextPendingAfter('display'); }
}
async function actSerial(kind) {
  const inp = $('ser_input');
  let patch;
  if (kind === 'auto') patch = { user: null, user_unreadable: false, user_absent: false, confirmed: false };
  else if (kind === 'absent') patch = { user: '', user_absent: true, user_unreadable: false, confirmed: true };
  else if (kind === 'unreadable') patch = { user: '?', user_unreadable: true, user_absent: false, confirmed: true };
  else {
    let v = inp.value.trim();
    if (v === '?') patch = { user: '?', user_unreadable: true, user_absent: false, confirmed: true };
    else {
      const dg = digitsOnly(v);
      if (dg.length < 5 || dg.length > 20) { inp.classList.add('bad'); toast('serial digits or ? (leave empty → Absent)'); return; }
      patch = { user: dg, user_absent: false, user_unreadable: false, confirmed: true };
    }
  }
  if (await save('serial', patch)) { render(); if (kind === 'confirm') nextPendingAfter('serial'); }
}
$('prev').onclick = () => { cur = Math.max(0, cur - 1); render(); };
$('next').onclick = () => { cur = Math.min(order.length - 1, cur + 1); render(); };
$('filter').onchange = buildOrder;
$('fullimg').onclick = () => $('fullimg').classList.toggle('zoom');
$('disp_auto').onclick = () => actDisplay('auto');
$('disp_unreadable').onclick = () => actDisplay('unreadable');
$('disp_confirm').onclick = () => actDisplay('confirm');
$('ser_auto').onclick = () => actSerial('auto');
$('ser_absent').onclick = () => actSerial('absent');
$('ser_unreadable').onclick = () => actSerial('unreadable');
$('ser_confirm').onclick = () => actSerial('confirm');
$('disp_input').addEventListener('input', e => {
  const dg = digitsOnly(e.target.value);
  if (e.target.value.trim() !== '?' && dg.length >= 7 && dg.length <= 8) e.target.value = dg;
});
$('disp_input').addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); actDisplay('confirm'); } });
$('ser_input').addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); actSerial('confirm'); } });
$('ser_input').addEventListener('input', e => {
  const dg = digitsOnly(e.target.value);
  if (e.target.value.trim() !== '?') e.target.value = dg;
});
document.addEventListener('keydown', e => {
  if (document.activeElement && document.activeElement.tagName === 'INPUT') return;
  if (e.key === 'ArrowLeft') { cur = Math.max(0, cur - 1); render(); }
  if (e.key === 'ArrowRight') { cur = Math.min(order.length - 1, cur + 1); render(); }
});
(async () => {
  const res = await fetch('/api/gt');
  GT = await res.json();
  buildOrder();
})();
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Local OCR GT review UI")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--gt", default=str(GT_FILE))
    args = ap.parse_args()
    store = Store(Path(args.gt))
    if not store.images:
        raise SystemExit("no images in GT file; run scripts/make_ocr_gt.py first")
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(store, UI_HTML))
    print(f"OCR GT review: http://{args.host}:{args.port}  ({len(store.images)} images)  Ctrl+C to stop", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
