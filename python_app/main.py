"""Loopback HTTP bridge for the unmodified ``gas_engine`` package.

Serious Python starts this script in a background thread when the Flutter app
launches. The app talks to it over localhost:

  GET  /health   -> {"ok": true, "python": "3.12.x"} once MeterEngine is loaded
  POST /analyze  -> raw image bytes in the body; returns MeterEngine.analyze_bytes() JSON

The engine itself (``gas_engine/``, ``configs/engine.yaml``, ``assets/engine/v1``)
is copied verbatim from the reference project and is not modified here.
"""

from __future__ import annotations

import json
import os
import socketserver
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

HOST = "127.0.0.1"
PORT = int(os.environ.get("GAS_OCR_PORT", "55001"))
MAX_UPLOAD_BYTES = 64 * 1024 * 1024

_engine = None
_engine_error = None
_analyze_lock = threading.Lock()

try:
    from gas_engine import MeterEngine

    _engine = MeterEngine()
    print("[gas-ocr] engine ready; app_dir=%s" % APP_DIR, flush=True)
except Exception:
    _engine_error = traceback.format_exc()
    print("[gas-ocr] engine init failed:\n" + _engine_error, flush=True)


class AnalyzeHandler(BaseHTTPRequestHandler):
    server_version = "GasOcrBridge/1.0"

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 (stdlib handler API)
        if self.path != "/health":
            self._send_json(404, {"error": "not_found"})
            return
        if _engine is not None:
            self._send_json(200, {"ok": True, "python": sys.version.split()[0]})
        else:
            self._send_json(200, {"ok": False, "error": _engine_error or "engine_not_initialised"})

    def do_POST(self) -> None:  # noqa: N802 (stdlib handler API)
        if self.path != "/analyze":
            self._send_json(404, {"error": "not_found"})
            return
        if _engine is None:
            self._send_json(503, {"error": "engine_not_ready", "detail": _engine_error})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            length = 0
        if length <= 0:
            self._send_json(400, {"error": "empty_body"})
            return
        if length > MAX_UPLOAD_BYTES:
            self._send_json(413, {"error": "image_too_large"})
            return
        data = self.rfile.read(length)
        if len(data) != length:
            self._send_json(400, {"error": "incomplete_body"})
            return
        try:
            with _analyze_lock:
                result = _engine.analyze_bytes(data)
        except Exception as exc:
            traceback.print_exc()
            self._send_json(
                500,
                {
                    "error": "analysis_failed",
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
            return
        self._send_json(200, result)

    def log_message(self, fmt: str, *args) -> None:
        print("[gas-ocr] " + (fmt % args), flush=True)


class BridgeServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def server_bind(self) -> None:
        # Avoid socket.getfqdn() during bind: it can stall on devices without DNS.
        socketserver.TCPServer.server_bind(self)
        self.server_name = HOST
        self.server_port = self.server_address[1]


def main() -> None:
    server = BridgeServer((HOST, PORT), AnalyzeHandler)
    print("[gas-ocr] listening on http://%s:%d" % (HOST, PORT), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
