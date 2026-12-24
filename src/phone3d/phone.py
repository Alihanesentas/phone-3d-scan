"""Scan with a phone: a web page that takes photos and shows the model.

``python -m phone3d.phone`` prints a QR code. The phone must be in the same network. The code
holds a key that is new on every start; without it the server accepts and shows nothing. The
connection is not encrypted, so use it at home and not in a public Wi-Fi.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import hmac
import json
import secrets
import socket
import socketserver
import sys
import threading
import traceback
from collections.abc import Callable, Sequence
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from phone3d.exif import PhotoError, read_photo

MAX_BYTES = 30_000_000
MAX_PIXELS = 60_000_000
MAX_PHOTOS = 80
"""All photos are compared with each other, so more would take very long."""
KEY_HEADER = "X-Phone3d-Key"
MODEL_FILES = {
    f"/{name}{end}": kind
    for name in ("model", "everything")
    for end, kind in ((".glb", "model/gltf-binary"), (".html", "text/html; charset=utf-8"))
}
PAGE = Path(__file__).with_name("phone.html")

Engine = Callable[[Sequence[Path], Path, Callable[[str], None]], str]
"""Turns photos into the ``MODEL_FILES`` in a folder. Reports progress and
returns a summary; a ValueError holds a message for the user."""


class Refused(Exception):
    """A request that cannot be done now; the message is shown on the phone."""

    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


class Scan:
    """One set of photos and its model. Requests arrive in several threads."""

    def __init__(self, folder: Path, engine: Engine) -> None:
        self.folder, self._engine = folder, engine
        self._lock = threading.Lock()
        self._photos: list[Path] = []
        self._known: set[bytes] = set()  # digests of the photos
        self._state, self._message = "collecting", ""
        self._warnings: list[str] = []
        self._runs = 0
        self._model: tuple[Path, str] | None = None  # folder and summary of the last model

    def status(self) -> dict:
        """State (collecting, running, done or failed) and what to tell the user."""
        with self._lock:
            return {
                "state": self._state,
                "photos": len(self._photos),
                "message": self._message,
                "warnings": list(self._warnings),
            }

    def file(self, name: str) -> Path | None:
        """A file of the finished model."""
        with self._lock:
            return self._model[0] / name if self._state == "done" and self._model else None

    @property
    def running(self) -> bool:
        return self.status()["state"] == "running"

    def add(self, data: bytes) -> None:
        """Keep a photo if it is a JPEG of a reasonable size.

        A photo that is already here is ignored: when adding to a scan it is easy to choose
        some of the old ones again.
        """
        digest = hashlib.sha256(data).digest()
        with self._lock:
            if self._state != "collecting":
                raise Refused(HTTPStatus.CONFLICT, "this scan has already started")
            if digest in self._known:
                return
            if len(self._photos) >= MAX_PHOTOS:
                raise Refused(HTTPStatus.CONFLICT, f"{MAX_PHOTOS} photos are the limit")
            path = self.folder / "images" / f"photo-{len(self._photos) + 1:02d}.jpg"
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            except OSError as error:
                path.unlink(missing_ok=True)
                raise Refused(HTTPStatus.INSUFFICIENT_STORAGE, _storage_problem(error)) from None
            try:
                photo = read_photo(path)
            except PhotoError:
                path.unlink()
                message = "not a JPEG photo; set the camera to JPEG or 'Most Compatible'"
                raise Refused(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, message) from None
            if not 0 < photo.width * photo.height <= MAX_PIXELS:
                path.unlink()
                raise Refused(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "the photo has too many pixels")
            self._photos.append(path)
            self._known.add(digest)

    def start(self) -> None:
        """Build the model in the background."""
        with self._lock:
            if self._state != "collecting":
                raise Refused(HTTPStatus.CONFLICT, "this scan has already started")
            if len(self._photos) < 2:
                raise Refused(HTTPStatus.CONFLICT, "add photos first")
            self._state, self._message, self._warnings = "running", "starting", []
            self._runs += 1
            folder = self.folder / f"model-{self._runs}"
        threading.Thread(target=self._run, args=(folder,), daemon=True).start()

    def reopen(self) -> None:
        """Take more photos for a scan that is over; the ones it has stay."""
        with self._lock:
            if self._state == "running":
                raise Refused(HTTPStatus.CONFLICT, "the model is still being built")
            self._state, self._message = "collecting", ""

    def _run(self, folder: Path) -> None:
        """Build the model in ``folder``. If that fails, an earlier model stays in use."""
        try:
            folder.mkdir(parents=True, exist_ok=True)
            state, message = "done", self._engine(self._photos, folder, self._log)
        except ValueError as error:
            state, message = "failed", str(error)
        except OSError as error:
            traceback.print_exc()
            state, message = "failed", _storage_problem(error)
        except Exception:
            traceback.print_exc()
            state, message = "failed", "unexpected error; the terminal shows the details"
        print(f"{state}: {message} ({folder})")
        with self._lock:
            if state == "done":
                self._model = folder, message
            elif self._model:
                self._warnings.append(
                    f"this is the model from before; the new try failed: {message}"
                )
                state, message = "done", self._model[1]
            self._state, self._message = state, message

    def _log(self, message: str) -> None:
        with self._lock:
            if message.startswith("warning: "):
                self._warnings.append(message.removeprefix("warning: "))
            else:
                self._message = message
        print(message)


def _storage_problem(error: OSError) -> str:
    if error.errno in (errno.ENOSPC, errno.EDQUOT):
        return "the disk of the computer is full"
    return f"the computer cannot use its disk: {error.strerror or error}"


class Server(ThreadingHTTPServer):
    """Serves the page to everyone, and everything else to those who have the key."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], folder: Path, engine: Engine) -> None:
        super().__init__(address, _Handler)
        self.key = secrets.token_urlsafe(16)
        self._folder, self._engine = folder, engine
        self._lock = threading.Lock()
        self.scan = self._new_scan()

    def server_bind(self) -> None:
        """Without the name lookup of HTTPServer, which can take long in home networks."""
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address) -> None:
        """A phone that leaves in the middle of a request is nothing to report."""
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)

    @property
    def url(self) -> str:
        """Address for the phone. Browsers do not send the part after # over the network."""
        host, port = self.server_address[:2]
        return f"http://{host}:{port}/#{self.key}"

    def renew(self) -> None:
        """Begin a new scan; the files of the old one stay."""
        with self._lock:
            if self.scan.running:
                raise Refused(HTTPStatus.CONFLICT, "the model is still being built")
            self.scan = self._new_scan()

    def _new_scan(self) -> Scan:
        name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        return Scan(self._folder / name, self._engine)


class _Handler(BaseHTTPRequestHandler):
    server: Server
    timeout = 60  # seconds without data, so that a lost phone does not hold a thread

    def do_GET(self) -> None:
        if self.path == "/":
            self._send(HTTPStatus.OK, "text/html; charset=utf-8", PAGE.read_bytes())
        elif self._allowed():
            if self.path == "/status":
                self._json(HTTPStatus.OK, self.server.scan.status())
            elif self.path in MODEL_FILES and (file := self.server.scan.file(self.path[1:])):
                self._send(HTTPStatus.OK, MODEL_FILES[self.path], file.read_bytes())
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:
        if not self._allowed():
            return
        try:
            data = self._body()
            match self.path:
                case "/photos":
                    self.server.scan.add(data)
                case "/start":
                    self.server.scan.start()
                case "/more":
                    self.server.scan.reopen()
                case "/new":
                    self.server.renew()
                case _:
                    raise Refused(HTTPStatus.NOT_FOUND, "not found")
        except Refused as refusal:
            self._json(refusal.status, {"error": str(refusal)})
        else:
            self._json(HTTPStatus.OK, self.server.scan.status())

    def _allowed(self) -> bool:
        """Whether the request has the key; if not, it is answered here."""
        key = self.headers.get(KEY_HEADER, "")
        if hmac.compare_digest(key.encode("utf-8", "replace"), self.server.key.encode()):
            return True
        self.close_connection = True  # the body, if any, stays unread
        self._json(HTTPStatus.FORBIDDEN, {"error": "scan the QR code again"})
        return False

    def _body(self) -> bytes:
        length = self.headers.get("Content-Length", "")
        if not (length.isascii() and length.isdigit()):
            self.close_connection = True
            raise Refused(HTTPStatus.LENGTH_REQUIRED, "the size of the upload is missing")
        if int(length) > MAX_BYTES:
            self.close_connection = True
            message = f"the photo is larger than {MAX_BYTES // 1_000_000} MB"
            raise Refused(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, message)
        data = self.rfile.read(int(length))
        if len(data) < int(length):
            self.close_connection = True
            raise Refused(HTTPStatus.BAD_REQUEST, "the upload was cut off")
        return data

    def _json(self, status: HTTPStatus, value: dict) -> None:
        self._send(status, "application/json", json.dumps(value).encode())

    def _send(self, status: HTTPStatus, kind: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "connect-src 'self'; frame-src blob:; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args) -> None:
        """Keep the terminal free for the QR code and the progress."""


def local_address() -> str:
    """Address of this computer in the local network."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        # Connecting a UDP socket sends nothing, but picks the outgoing network interface.
        probe.connect(("192.0.2.1", 9))
        return probe.getsockname()[0]


def qr_text(url: str) -> str:
    """``url`` as a QR code for the terminal, black on white whatever the theme."""
    import cv2
    import numpy as np

    dark = np.pad(cv2.QRCodeEncoder.create().encode(url) < 128, 4)
    if len(dark) % 2:
        dark = np.pad(dark, ((0, 1), (0, 0)))
    symbols = {(0, 0): " ", (1, 0): "▀", (0, 1): "▄", (1, 1): "█"}
    rows = zip(dark[::2].astype(int), dark[1::2].astype(int), strict=True)
    lines = ("".join(symbols[t, b] for t, b in zip(*row, strict=True)) for row in rows)
    return "\n".join(f"\x1b[30;107m{line}\x1b[0m" for line in lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m phone3d.phone", description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("out/phone"), help="folder for scans")
    parser.add_argument("--host", help="address to use if the automatic one is wrong")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    from phone3d.scan import scan_photos

    try:
        server = Server((args.host or local_address(), args.port), args.out, scan_photos)
    except OSError as error:
        hint = "; is it already running? --port picks another number"
        in_use = error.errno == errno.EADDRINUSE
        parser.error(f"cannot open the page in the local network: {error}{hint if in_use else ''}")
    print(qr_text(server.url))
    print(f"Scan this code with the phone, or open {server.url}")
    print("The phone must be in the same Wi-Fi. Press Ctrl+C to stop.")
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
