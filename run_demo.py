"""Serve the eye-rest demo on this Mac only. Camera access stays in the browser."""
import argparse
import json
from math import isfinite
import re
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

WEB = Path(__file__).resolve().parent / "demo_web"
APP_ID = "single-eye-resnet18-demo"
HOST = "127.0.0.1"
MAX_BYTES = 2 * 1024 * 1024
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/session.js": ("session.js", "text/javascript; charset=utf-8"),
}


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def send_data(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Permissions-Policy", "camera=(self), microphone=()")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, status, obj):
        self.send_data(status, "application/json", json.dumps(obj, ensure_ascii=False).encode())

    def local_request(self):
        hosts = {f"{name}:{self.server.server_port}" for name in (HOST, "localhost")}
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        if host in hosts and (origin is None or origin == f"http://{host}"):
            return True
        self.send_json(403, {"error": "이 맥의 데모 페이지에서만 연결할 수 있어요."})
        return False

    def do_GET(self):
        if not self.local_request():
            return
        path = self.path.split("?", 1)[0]
        if path == "/api/health":
            self.send_json(200, {"app": APP_ID, "ready": True})
        elif path == "/favicon.ico":
            self.send_data(204, "image/x-icon", b"")
        elif path in ASSETS:
            filename, mime = ASSETS[path]
            self.send_data(200, mime, (WEB / filename).read_bytes())
        else:
            self.send_json(404, {"error": "페이지를 찾을 수 없어요."})

    def do_POST(self):
        if not self.local_request():
            return
        if self.path != "/api/frame":
            self.send_json(404, {"error": "지원하지 않는 요청이에요."})
            return
        if self.headers.get_content_type() != "image/jpeg":
            self.send_json(415, {"error": "JPEG 프레임이 필요해요."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BYTES:
            self.send_json(413, {"error": "프레임 크기를 확인해 주세요."})
            return
        data = self.rfile.read(length)
        if len(data) != length:
            self.send_json(400, {"error": "프레임 전송이 중단됐어요."})
            return
        if not self.server.inference_lock.acquire(timeout=1):
            self.send_json(503, {"error": "다른 추론 요청이 진행 중이에요."})
            return
        try:
            session_id = self.headers.get("X-Eye-Session", "")
            if not re.fullmatch(r"[0-9a-f-]{36}", session_id):
                session_id = None
            try:
                captured_at = float(self.headers.get("X-Eye-Captured-At", "nan"))
            except ValueError:
                captured_at = float("nan")
            result = self.server.classifier.classify(
                data, session_id=session_id,
                captured_at=captured_at if isfinite(captured_at) and captured_at >= 0 else None,
            )
        except ValueError:
            self.send_json(400, {"error": "카메라 프레임을 읽을 수 없어요."})
            return
        except Exception as exc:
            print(f"Frame inference error: {type(exc).__name__}: {exc}", file=sys.stderr)
            self.send_json(500, {"error": "눈 인식을 다시 시작해 주세요."})
            return
        finally:
            self.server.inference_lock.release()
        self.send_json(200, result)

    def log_request(self, code="-", size="-"):
        if self.path != "/api/frame" or code != 200:
            super().log_request(code, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the page in the default browser")
    args = parser.parse_args()
    url = f"http://{HOST}:{args.port}"
    if args.open:
        try:
            with urlopen(url + "/api/health", timeout=1) as response:
                running = json.load(response).get("app") == APP_ID
        except (URLError, OSError, ValueError, AttributeError):
            running = False
        if running:
            webbrowser.open(url)
            return
    from demo_eyes import DemoEyeClassifier
    with ThreadingHTTPServer((HOST, args.port), Handler) as server:
        server.classifier = DemoEyeClassifier()
        server.inference_lock = threading.Lock()
        print(f"눈 휴식 데모  {url}  ·  종료하려면 Ctrl+C", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            with server.inference_lock:
                server.classifier.close()


if __name__ == "__main__":
    main()
