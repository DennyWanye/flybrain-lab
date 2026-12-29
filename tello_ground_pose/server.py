"""Loopback-only browser relay on Mac and CPU observation backend on DGX."""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from pathlib import Path
import threading
import urllib.request
from urllib.parse import urlparse

LIMIT = 3_000_000
ASSETS = {"marker-10.svg", "marker-20.svg", "checkerboard.svg"}


def serve(port, *, backend=None, vision=None):
    if backend:
        parsed = urlparse(backend)
        if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.path not in ("", "/"):
            raise ValueError("backend must be a loopback HTTP SSH tunnel")
        backend = backend.rstrip("/")
    lock = threading.Lock()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, body, code=200, mime="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; media-src 'self' blob:")
            self.end_headers()
            self.wfile.write(data)

        def check_host(self):
            host = self.headers.get("Host")
            # An SSH tunnel preserves its local port in Host, which can differ
            # from this listener. Still reject non-loopback host names.
            if not host or not re.fullmatch(r"(?:127\.0\.0\.1|localhost):[0-9]{1,5}", host):
                raise ValueError("unexpected Host")
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + host:
                raise ValueError("cross-origin requests are refused")

        def forward(self, body=None):
            request = urllib.request.Request(backend + self.path, data=body,
                                            headers={"Content-Type": "application/json"})
            with opener.open(request, timeout=5) as response:
                self.respond(response.read(LIMIT), mime=response.headers.get("Content-Type", "application/json"))

        def do_GET(self):
            try:
                self.check_host()
                if self.path == "/" and backend:
                    self.respond(Path(__file__).with_name("station.html").read_bytes(), mime="text/html; charset=utf-8")
                elif self.path == "/print":
                    if backend:
                        self.forward()
                    else:
                        edge = vision.marker_m * 1000
                        html = f'''<!doctype html><meta charset="utf-8"><title>地面定位打印页</title>
                        <style>@page{{size:A4 landscape;margin:15mm}}body{{font-family:sans-serif}}.page{{break-after:page}}
                        img{{display:block}}.markers{{display:flex;gap:25mm}}.marker{{padding:10mm;background:white}}
                        .ruler{{width:50mm;border-top:1mm solid black}}@media print{{button{{display:none}}}}</style>
                        <button onclick="print()">打印</button><section class="page"><h2>地面定位标记</h2>
                        <p>打印比例 100%，关闭适应纸张。黑色外边框边长 {edge:g} mm；周围保留白边。</p>
                        <div class="markers"><div class="marker">无人机标记 ID 10<img src="/assets/marker-10.svg"></div>
                        <div class="marker">手腕标记 ID 20<img src="/assets/marker-20.svg"></div></div>
                        <p>下面的线长 50 mm，打印后请用尺子核对：</p><div class="ruler"></div></section>
                        <section><h2>摄像头标定板</h2><p>每格 20 mm，10 × 7 格；粘贴在平整硬板上。</p>
                        <img src="/assets/checkerboard.svg"></section>'''
                        self.respond(html.encode(), mime="text/html; charset=utf-8")
                elif self.path == "/status":
                    if backend:
                        self.forward()
                    else:
                        with lock:
                            self.respond({"backend": "DGX CPU", "frames": vision.seq,
                                          "calibrated": vision.calibration is not None,
                                          "calibration_views": len(vision.board_points),
                                          "marker_edge_mm": vision.marker_m*1000,
                                          "latest": vision.latest, "REAL_FLIGHT_READY": False,
                                          "transmitted_flight_commands": 0})
                elif self.path.startswith("/assets/") and self.path[8:] in ASSETS:
                    if backend:
                        self.forward()
                    else:
                        self.respond((vision.output/"assets"/self.path[8:]).read_bytes(), mime="image/svg+xml")
                else:
                    self.respond({"error": "not_found"}, 404)
            except Exception as exc:
                self.respond({"error": str(exc)}, 503 if backend else 400)

        def do_POST(self):
            try:
                self.check_host()
                if self.path not in ("/frame", "/calibrate"):
                    self.respond({"error": "not_found"}, 404)
                    return
                if self.headers.get("Content-Type") != "application/json":
                    raise ValueError("application/json required")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= LIMIT:
                    raise ValueError("request size out of range")
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError("incomplete request")
                if backend:
                    self.forward(body)
                    return
                packet = json.loads(body)
                with lock:
                    if self.path == "/calibrate":
                        row = vision.calibrate()
                    else:
                        if packet.get("kind", "observe") not in ("observe", "calibration"):
                            raise ValueError("unexpected frame kind")
                        payload = base64.b64decode(packet["jpeg"], validate=True)
                        if not payload.startswith(b"\xff\xd8"):
                            raise ValueError("JPEG frame required")
                        row = vision.observe(payload, packet.get("kind", "observe"), packet.get("capture_ms"))
                self.respond(row)
            except Exception as exc:
                self.respond({"error": str(exc)}, 503 if backend else 400)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"GROUND_ONLY_READY http://127.0.0.1:{port} flight_commands=0", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        if vision:
            vision.close()
