"""Experiment 151. A loopback-only rating page and a separate locked scorer."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock

from binary.session151 import Session, score


def make_server(folder, port=15151):
    """Only the current image is served. No static directory, external assets or logs."""
    app = Session(folder)
    mutex = Lock()
    html = Path(__file__).with_name("rate151.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, body, mime="application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime+"; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                             "img-src data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def local(self):
            return self.headers.get("Host") in (f"127.0.0.1:{self.server.server_port}",
                                                f"localhost:{self.server.server_port}")

        def do_GET(self):
            if not self.local():
                return self.send(403, {})
            if self.path == "/":
                return self.send(200, html, "text/html")
            if self.path != "/state":
                return self.send(404, {})
            try:
                with mutex:
                    state = app.state()
            except Exception:
                return self.send(500, {"error": "Unable to read this session"})
            self.send(200, state)

        def do_POST(self):
            if (not self.local() or self.path != "/answer"
                    or self.headers.get("Origin") != "http://"+self.headers["Host"]
                    or self.headers.get_content_type() != "application/json"):
                return self.send(403, {})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 512:
                    raise ValueError
                body = json.loads(self.rfile.read(size))
                if type(body) is not dict or set(body) != {"id", "label"}:
                    raise ValueError
                with mutex:
                    state = app.answer(body["id"], body["label"])
            except (ValueError, TypeError):
                return self.send(400, {})
            except RuntimeError:
                return self.send(409, {})
            except Exception:
                return self.send(500, {})
            self.send(200, state)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("serve", "score", "status"))
    parser.add_argument("--session", required=True, type=Path)
    parser.add_argument("--port", type=int, default=15151)
    args = parser.parse_args()
    if args.command == "serve":
        with make_server(args.session, args.port) as server:
            print(f"Open http://127.0.0.1:{server.server_port}/ on this computer", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    elif args.command == "score":
        result = score(args.session)
        print(json.dumps(result["rating"]["primary"]))
    else:
        state = Session(args.session).state()
        print(json.dumps({k: state[k] for k in ("completed", "locked")}))
