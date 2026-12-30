"""Local app: a page on this computer only, nothing is uploaded anywhere."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
import os
from pathlib import Path
import re
import tempfile
import threading
import traceback
from urllib.parse import parse_qs, unquote, urlparse
import webbrowser
import zipfile

from . import photo
from .images import IMAGE_EXT
from .pipeline import MESH_EXT, Options, convert
from .voxelize import InputError

HERE = Path(__file__).parent
MAX_UPLOAD = 400 * 1024 * 1024
SLOTS = {"main", "front", "top"}


class State:
    def __init__(self, out):
        self.out = Path(out).resolve()
        self.tmp = Path(tempfile.mkdtemp(prefix="brickforge_"))
        self.lock = threading.Lock()
        self.job = {"state": "idle"}

    def start(self, req):
        with self.lock:
            if self.job["state"] == "running":
                raise InputError("A conversion is already running.")
            self.job = {"state": "running", "stage": "Starting"}
        threading.Thread(target=self._run, args=(req,), daemon=True).start()

    def _file(self, name):
        if not name:
            return None
        p = self.tmp / Path(name).name
        if not p.is_file():
            raise InputError("The uploaded file is missing. Choose it again.")
        return p

    @staticmethod
    def _size(text):
        if not (text or "").strip():
            return None
        nums = re.findall(r"\d+(?:\.\d+)?", text.replace(",", " "))
        if len(nums) != 3:
            raise InputError("Real size needs three numbers: length, width and height, such as 478 x 203 x 114.")
        return tuple(map(float, nums))

    @staticmethod
    def _wheels(text):
        if not (text or "").strip():
            return None
        nums = re.findall(r"\d+(?:\.\d+)?", text)
        if len(nums) != 3:
            raise InputError("Wheel positions need three numbers in percent of the length: front, rear and diameter, such as 18 78 15.")
        return tuple(map(float, nums))

    def _run(self, req):
        try:
            o = req.get("options", {})
            opt = Options(studs=int(o.get("studs", 24)), detail=o.get("detail", "fine"), colors=int(o.get("colors", 1)),
                          hollow=bool(o.get("hollow")), max_len=int(o.get("max_len", 8)),
                          clearance=float(o.get("clearance", 0.05)), scale=float(o.get("scale", 1)),
                          bed=(float(o.get("bed_x", 256)), float(o.get("bed_y", 256))),
                          up=o.get("up", "auto"), turn=int(o.get("turn", 0)),
                          flat=bool(o.get("flat")), mirror=bool(o.get("mirror", True)),
                          real_size=self._size(o.get("real_size")), style=o.get("style", "bricks"),
                          rolling=bool(o.get("rolling", True)), wheels=self._wheels(o.get("wheels")))
            main = self._file(req.get("main"))
            if main is None:
                raise InputError("Choose a file first.")
            r = convert(main, self.out, opt, self._file(req.get("front")), self._file(req.get("top")),
                        (req.get("name") or "").strip() or "model",
                        log=lambda s: self.job.update(stage=s))
            self.job = {"state": "done", "result": r}
        except InputError as e:
            self.job = {"state": "error", "message": str(e)}
        except (TypeError, ValueError) as e:
            traceback.print_exc()
            self.job = {"state": "error", "message": f"One of the settings or the file is not usable: {e}"}
        except Exception as e:
            traceback.print_exc()
            self.job = {"state": "error", "message": f"Unexpected problem: {e}. Details are in the black window."}


def make_handler(st: State):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype="application/json", code=200, extra=None):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _local(self):
            """Refuse requests that other websites make through the user's browser."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            origin = self.headers.get("Origin")
            ok = host in ("127.0.0.1", "localhost") and (
                origin is None or urlparse(origin).netloc == self.headers.get("Host"))
            if not ok:
                self._send({"message": "Not allowed"}, code=403)
            return ok

        def do_GET(self):
            if not self._local():
                return
            u = urlparse(self.path)
            if u.path == "/":
                page = (HERE / "app.html").read_text(encoding="utf-8").replace(
                    "{{VIEWER}}", (HERE / "viewer.js").read_text(encoding="utf-8")).replace(
                    "{{ACCEPT}}", ",".join(sorted(MESH_EXT | IMAGE_EXT))).replace(
                    "{{AI}}", "true" if photo.available() else "false")
                return self._send(page.encode(), "text/html; charset=utf-8")
            if u.path == "/status":
                return self._send(st.job)
            if u.path.startswith(("/output/", "/zip/")):
                rel = unquote(u.path.split("/", 2)[2])
                p = (st.out / rel).resolve()
                if st.out not in p.parents:
                    return self._send({"message": "Not found"}, code=404)
                if u.path.startswith("/zip/") and p.is_dir():
                    buf = io.BytesIO()
                    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                        for f in sorted(p.rglob("*")):
                            if f.is_file():
                                z.write(f, f.relative_to(p.parent))
                    return self._send(buf.getvalue(), "application/zip",
                                      extra={"Content-Disposition": f'attachment; filename="{p.name}.zip"'})
                if p.is_file():
                    ct = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
                    return self._send(p.read_bytes(), ct + ("; charset=utf-8" if ct.startswith("text/") else ""))
            self._send({"message": "Not found"}, code=404)

        def do_POST(self):
            if not self._local():
                return
            u = urlparse(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_UPLOAD:
                self.close_connection = True
                return self._send({"message": "That file is over 400 MB."}, code=413)
            body = self.rfile.read(n)
            try:
                if u.path == "/upload":
                    q = parse_qs(u.query)
                    slot, name = q["slot"][0], Path(q["name"][0]).name
                    ext = Path(name).suffix.lower()
                    if slot not in SLOTS or ext not in MESH_EXT | IMAGE_EXT:
                        raise InputError(f"{ext or 'This file type'} is not supported.")
                    (st.tmp / (slot + ext)).write_bytes(body)
                    return self._send({"file": slot + ext})
                if u.path == "/convert":
                    st.start(json.loads(body))
                    return self._send({"ok": True})
                if u.path == "/open":
                    p = (st.out / json.loads(body)["slug"]).resolve()
                    if st.out in p.parents and p.is_dir() and hasattr(os, "startfile"):
                        os.startfile(p)
                    return self._send({"ok": True})
            except InputError as e:
                return self._send({"message": str(e)}, code=400)
            except (KeyError, ValueError):
                return self._send({"message": "Bad request"}, code=400)
            self._send({"message": "Not found"}, code=404)
    return H


class Server(ThreadingHTTPServer):
    allow_reuse_address = False      # on Windows, True lets two copies share one port
    daemon_threads = True


def serve(out="output", port=8765, open_browser=True):
    if os.environ.get("BRICKFORGE_NO_BROWSER"):
        open_browser = False
    st = State(out)
    for p in range(port, port + 20):
        try:
            srv = Server(("127.0.0.1", p), make_handler(st))
            break
        except OSError:
            continue
    else:
        raise SystemExit("No free port found.")
    url = f"http://127.0.0.1:{p}/"
    print(f"BrickForge is running at {url}\nClose this window to stop it.", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
