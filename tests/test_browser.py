"""The phone page in a real browser, from choosing photos to turning the model.

Runs only when ``PHONE3D_BROWSER`` is ``chrome`` or ``safari``, with the driver that belongs to
the browser. The browser is controlled over the WebDriver protocol, which is plain HTTP.
"""

import base64
import functools
import json
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import pytest

from phone3d.camera import orbit
from phone3d.phone import Server
from phone3d.scan import scan_photos
from phone3d.synthetic import Scene

BROWSER = os.environ.get("PHONE3D_BROWSER", "")
pytestmark = pytest.mark.skipif(not BROWSER, reason="PHONE3D_BROWSER is not set")

ELEMENT = "element-6066-11e4-a52e-4f735466cecf"  # the name of a reference, from the standard
PICTURES = Path(os.environ.get("PHONE3D_PICTURES", "out/browser"))


class Browser:
    """A window of the size of a phone, where the browser can do that."""

    def __init__(self, downloads: Path) -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        if BROWSER == "chrome":
            folder = os.environ.get("CHROMEWEBDRIVER")
            driver = Path(folder) / "chromedriver" if folder else shutil.which("chromedriver")
            wanted = {
                "browserName": "chrome",
                "goog:loggingPrefs": {"browser": "ALL"},
                "goog:chromeOptions": {
                    "args": ["--headless=new", "--no-sandbox", "--enable-unsafe-swiftshader"],
                    "mobileEmulation": {
                        "deviceMetrics": {"width": 390, "height": 844, "pixelRatio": 2}
                    },
                    "prefs": {"download.default_directory": str(downloads)},
                },
            }
        else:
            driver, wanted = "safaridriver", {"browserName": "safari"}
        self._driver = subprocess.Popen([str(driver), f"--port={port}"])
        self._url = f"http://127.0.0.1:{port}"
        for _ in range(100):
            try:
                self._ask("GET", "/status")
                break
            except OSError:
                time.sleep(0.1)
        body = {"capabilities": {"alwaysMatch": wanted}}
        self._url += "/session/" + self._ask("POST", "/session", body)["sessionId"]

    def _ask(self, method: str, path: str, body: dict | None = None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self._url + path, data, method=method)
        request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=60) as answer:
                return json.load(answer)["value"]
        except urllib.error.HTTPError as error:
            raise AssertionError(f"{method} {path}: {error.read().decode()}") from None

    def close(self) -> None:
        try:
            self._ask("DELETE", "")
        finally:
            self._driver.terminate()
            self._driver.wait(10)

    def open(self, url: str) -> None:
        self._ask("POST", "/url", {"url": url})

    def run(self, script: str, *args):
        return self._ask("POST", "/execute/sync", {"script": script, "args": args})

    def element(self, css: str) -> dict:
        return self._ask("POST", "/element", {"using": "css selector", "value": css})

    def click(self, css: str) -> None:
        self._ask("POST", f"/element/{self.element(css)[ELEMENT]}/click", {})

    def choose(self, files: list[Path]) -> None:
        text = "\n".join(str(f) for f in files)
        self._ask("POST", f"/element/{self.element('#files')[ELEMENT]}/value", {"text": text})

    def frame(self, css: str | None) -> None:
        self._ask("POST", "/frame", {"id": self.element(css) if css else None})

    def drag(self, *fingers: list[tuple[int, int]]) -> None:
        """Move one or more fingers over the middle of the frame, each along its points."""
        kind = "touch" if BROWSER == "chrome" else "mouse"
        width, height = self.run("return [innerWidth, innerHeight]")
        actions = []
        for i, points in enumerate(fingers):
            moves = [
                {"type": "pointerMove", "x": width // 2 + x, "y": height // 2 + y, "duration": 50}
                for x, y in points
            ]
            down, up = ({"type": f"pointer{what}", "button": 0} for what in ("Down", "Up"))
            steps = [moves[0], down, *moves[1:], up]
            finger = {"type": "pointer", "id": f"finger{i}", "actions": steps}
            actions.append({**finger, "parameters": {"pointerType": kind}})
        self._ask("POST", "/actions", {"actions": actions})

    def picture(self, name: str) -> None:
        PICTURES.mkdir(parents=True, exist_ok=True)
        data = base64.b64decode(self._ask("GET", "/screenshot"))
        (PICTURES / f"{BROWSER}-{name}.png").write_bytes(data)

    def complaints(self) -> list[str]:
        """Errors in the console, such as things the security policy of the page stopped."""
        if BROWSER != "chrome":
            return []
        lines = self._ask("POST", "/se/log", {"type": "browser"})
        return [line["message"] for line in lines if line["level"] == "SEVERE"]

    def wait(self, script: str, seconds: float = 20):
        """Wait until ``script`` returns something true, and return that."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if value := self.run(script):
                return value
            time.sleep(0.2)
        self.picture("stuck")
        text = self.run("return document.body.innerText")
        raise AssertionError(f"never happened: {script}\nthe page says:\n{text}")

    def wait_text(self, css: str, text: str, seconds: float = 20) -> None:
        shown = "const e = document.querySelector(arguments[0]);"
        shown += "return !e.closest('[hidden]') && e.textContent.includes(arguments[1])"
        end = time.monotonic() + seconds
        while not self.run(shown, css, text):
            if time.monotonic() > end:
                self.picture("stuck")
                page = self.run("return document.body.innerText")
                raise AssertionError(f"{css} never says {text!r}; the page says:\n{page}")
            time.sleep(0.2)


@pytest.fixture
def browser(tmp_path):
    browser = Browser(tmp_path)
    yield browser
    browser.close()


@pytest.fixture
def server(tmp_path):
    engine = functools.partial(scan_photos, focal_35mm=30)
    server = Server(("127.0.0.1", 0), tmp_path / "scans", engine)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def photos(tmp_path_factory):
    folder = tmp_path_factory.mktemp("photos")
    scene, paths = Scene(), []
    for i, camera in enumerate(orbit(16, width=480, height=360)):
        rgb = scene.render(camera, samples=1, noise=1.0, seed=i)[0]
        paths.append(folder / f"IMG_{i + 1}.jpg")
        cv2.imwrite(str(paths[-1]), rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    return paths


def _coloured_share(browser: Browser) -> float:
    """Share of the pixels of the 3D view that show the model."""
    return browser.run("""
        draw();
        const p = new Uint8Array(4 * canvas.width * canvas.height);
        gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, p);
        let n = 0;
        for (let i = 3; i < p.length; i += 4) n += p[i] > 0;
        return n / (p.length / 4);""")


def _triangles(browser: Browser) -> int:
    """Look into the frame with the model until it is there."""
    for _ in range(50):
        browser.frame("#view")
        count = browser.run("return typeof faces === 'undefined' ? 0 : faces.length / 12")
        if count:
            return count
        browser.frame(None)
        time.sleep(0.2)
    raise AssertionError("the frame shows no model")


def test_from_photos_to_model(browser, server, photos, tmp_path):
    # Without the key, then with it: only the part after # changes.
    browser.open(server.url.split("#")[0])
    browser.wait_text("#error", "scan the QR code again")
    browser.open(server.url)
    browser.wait("return !document.getElementById('collecting').hidden")
    assert browser.run("return document.getElementById('error').hidden")
    assert browser.run("return document.documentElement.scrollWidth <= innerWidth")
    browser.picture("1-start")

    # The network is away for a moment while the photos are sent.
    server.verify_request = lambda *_: False
    threading.Timer(0.7, lambda: delattr(server, "verify_request")).start()
    browser.choose(photos[:12])
    browser.wait_text("#count", "12 photos")
    browser.wait("return !document.getElementById('start').disabled")
    assert browser.run("return document.getElementById('error').hidden")

    # It is away for good.
    server.verify_request = lambda *_: False
    browser.choose(photos[12:14])
    browser.wait_text("#error", "2 photos are missing")
    browser.picture("2-no-network")
    del server.verify_request

    browser.click("#start")
    browser.wait_text("#step", "")
    browser.picture("3-running")
    browser.wait("return !document.getElementById('done').hidden", 240)
    browser.wait_text("#summary", "12 of 12 photos")

    # The model is drawn, and turns and grows with the fingers.
    small = _triangles(browser)
    browser.wait("return document.readyState === 'complete'")
    assert 0.02 < _coloured_share(browser) < 0.95
    yaw, away = browser.run("return [yaw, away]")
    browser.drag([(0, 0), (30, 0), (60, 0)])
    assert browser.run("return yaw") - yaw == pytest.approx(60 * 0.008, abs=0.05)
    if BROWSER == "chrome":
        browser.drag([(-20, 0), (-40, 0), (-60, 0)], [(20, 0), (40, 0), (60, 0)])
        assert browser.run("return away") < 0.6 * away
    browser.frame(None)
    browser.picture("4-model")

    browser.click("#switch")
    browser.wait_text("#switch", "Show only the object")
    for _ in range(50):
        large = _triangles(browser)
        browser.frame(None)
        if large != small:
            break
        time.sleep(0.2)
    assert large > small
    browser.picture("5-everything")

    browser.wait("return model !== null")
    browser.click("#save")
    if BROWSER == "chrome":
        for _ in range(50):
            if (tmp_path / "scan.glb").exists():
                break
            time.sleep(0.2)
        assert (tmp_path / "scan.glb").read_bytes().startswith(b"glTF")

    # A page that is loaded again finds the model.
    browser.open("about:blank")
    browser.open(server.url)
    assert _triangles(browser) == small
    browser.frame(None)

    # More photos, two of them for the second time.
    browser.click("#more")
    browser.wait_text("#count", "12 photos")
    browser.choose(photos[10:])
    browser.wait_text("#count", "16 photos")
    browser.wait("return !document.getElementById('start').disabled")
    browser.click("#start")
    browser.wait("return !document.getElementById('done').hidden", 240)
    browser.wait_text("#summary", "16 of 16 photos")
    assert _triangles(browser) != small
    browser.frame(None)

    browser.click("#again")
    browser.wait("return !document.getElementById('collecting').hidden")
    assert browser.run("return document.getElementById('count').textContent") == ""
    known = "ERR_EMPTY_RESPONSE", "403"  # what this test provokes
    assert not [m for m in browser.complaints() if not any(k in m for k in known)]
