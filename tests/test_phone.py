import errno
import http.client
import json
import socket
import struct
import threading
import time
from pathlib import Path

import pytest

from phone3d.phone import MAX_BYTES, PAGE, Server, local_address


def _jpeg(width=40, height=30, number=0) -> bytes:
    """Headers of a JPEG, which is all the server looks at, and a number to tell them apart."""
    size = struct.pack(">HBHHB", 8, 8, height, width, 0)
    return b"\xff\xd8\xff\xc0" + size + b"\xff\xda" + bytes([number])


class Phone:
    """A client that has the key, unless told otherwise."""

    def __init__(self, server: Server) -> None:
        self.server = server

    def ask(self, method, path, body=None, key=None, **headers):
        connection = http.client.HTTPConnection(*self.server.server_address[:2], timeout=10)
        headers = {"X-Phone3d-Key": self.server.key if key is None else key, **headers}
        connection.request(method, path, body, headers)
        answer = connection.getresponse()
        data = answer.read()
        connection.close()
        is_json = answer.headers["Content-Type"] == "application/json"
        return answer.status, json.loads(data) if is_json else data

    def wait(self):
        for _ in range(200):
            _, status = self.ask("GET", "/status")
            if status["state"] != "running":
                return status
            time.sleep(0.02)
        raise AssertionError("the scan did not end")


@pytest.fixture
def open_phone(tmp_path):
    """Start a server with the given engine and return a phone for it."""
    servers = []

    def start(engine=lambda photos, folder, log: ""):
        server = Server(("127.0.0.1", 0), tmp_path / "scans", engine)
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        servers.append(server)
        return Phone(server)

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def test_whole_scan(open_phone):
    seen = []

    def engine(photos, folder, log):
        seen.extend(p.name for p in photos)
        log("warning: too dark")
        log("working")
        (folder / "model.glb").write_bytes(b"glTF model")
        (folder / "model.html").write_bytes(b"<p>model")
        (folder / "everything.glb").write_bytes(b"glTF everything")
        return "7 triangles"

    phone = open_phone(engine)
    assert phone.ask("GET", "/")[1] == PAGE.read_bytes()
    assert phone.ask("GET", "/model.glb")[0] == 404
    for count in (1, 2):
        assert phone.ask("POST", "/photos", _jpeg(number=count))[1]["photos"] == count
    assert phone.ask("POST", "/start")[0] == 200
    status = phone.wait()
    assert status == {
        "state": "done",
        "photos": 2,
        "message": "7 triangles",
        "warnings": ["too dark"],
    }
    assert seen == ["photo-01.jpg", "photo-02.jpg"]
    assert phone.ask("GET", "/model.glb") == (200, b"glTF model")
    assert phone.ask("GET", "/model.html") == (200, b"<p>model")
    assert phone.ask("GET", "/everything.glb") == (200, b"glTF everything")
    assert phone.ask("POST", "/new")[1]["state"] == "collecting"
    assert phone.ask("GET", "/model.glb")[0] == 404


@pytest.mark.parametrize("key", ["", "wrong", "é"])
@pytest.mark.parametrize(
    ("method", "path"),
    [("GET", "/status"), ("GET", "/model.glb"), ("POST", "/photos"), ("POST", "/start")],
)
def test_nothing_without_the_key(open_phone, tmp_path, method, path, key):
    phone = open_phone()
    assert phone.ask(method, path, _jpeg(), key=key.encode())[0] == 403
    assert not (tmp_path / "scans").exists()


def test_page_does_not_hold_the_key(open_phone):
    phone = open_phone()
    assert phone.server.key.encode() not in phone.ask("GET", "/", key="")[1]
    assert phone.server.url.endswith("/#" + phone.server.key)
    assert open_phone().server.key != phone.server.key


@pytest.mark.parametrize(
    ("body", "status", "reason"),
    [
        (b"", 415, "not a JPEG"),
        (b"\x89PNG\r\n\x1a\n", 415, "not a JPEG"),
        (b"\0\0\0\x18ftypheic", 415, "not a JPEG"),
        (_jpeg(60000, 60000), 413, "too many pixels"),
        (_jpeg(0, 30), 413, "too many pixels"),
    ],
)
def test_refused_photos_leave_no_file(open_phone, tmp_path, body, status, reason):
    phone = open_phone()
    answer = phone.ask("POST", "/photos", body)
    assert answer[0] == status
    assert reason in answer[1]["error"]
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_too_large_upload_is_not_read(open_phone):
    phone = open_phone()
    headers = {"Content-Length": str(MAX_BYTES + 1)}
    assert phone.ask("POST", "/photos", b"", **headers)[0] == 413
    assert phone.ask("POST", "/photos", b"", **{"Content-Length": "-1"})[0] == 411


def test_number_of_photos_is_limited(open_phone, monkeypatch):
    monkeypatch.setattr("phone3d.phone.MAX_PHOTOS", 2)
    phone = open_phone()
    answers = [phone.ask("POST", "/photos", _jpeg(number=i))[0] for i in range(3)]
    assert answers == [200, 200, 409]


def test_wrong_order_of_steps(open_phone):
    go_on = threading.Event()
    phone = open_phone(lambda photos, folder, log: str(go_on.wait(10)))
    assert phone.ask("POST", "/start")[1]["error"] == "add photos first"
    phone.ask("POST", "/photos", _jpeg(number=1))
    phone.ask("POST", "/photos", _jpeg(number=2))
    phone.ask("POST", "/start")
    for path in ("/photos", "/start", "/more", "/new"):
        assert phone.ask("POST", path, _jpeg())[0] == 409
    go_on.set()
    assert phone.wait()["state"] == "done"


def test_add_photos_to_a_finished_scan(open_phone):
    runs = []

    def engine(photos, folder, log):
        runs.append(len(photos))
        log("warning: gap")
        if len(photos) < 3:
            raise ValueError("no overlap")
        (folder / "model.glb").write_bytes(b"glTF")
        return "done"

    phone = open_phone(engine)
    phone.ask("POST", "/photos", _jpeg(number=1))
    phone.ask("POST", "/photos", _jpeg(number=2))
    phone.ask("POST", "/start")
    assert phone.wait()["state"] == "failed"
    status = phone.ask("POST", "/more")[1]
    assert (status["state"], status["photos"]) == ("collecting", 2)
    assert phone.ask("POST", "/photos", _jpeg(number=2))[1]["photos"] == 2  # chosen again
    assert phone.ask("POST", "/photos", _jpeg(number=3))[1]["photos"] == 3
    phone.ask("POST", "/start")
    status = phone.wait()
    assert (status["state"], status["warnings"], runs) == ("done", ["gap"], [2, 3])


def test_a_failed_second_try_keeps_the_first_model(open_phone):
    def engine(photos, folder, log):
        (folder / "model.glb").write_bytes(b"glTF %d" % len(photos))
        if len(photos) == 3:
            raise ValueError("no overlap")
        return f"{len(photos)} photos"

    phone = open_phone(engine)
    for number in (1, 2, 3, 4):
        phone.ask("POST", "/photos", _jpeg(number=number))
        if number > 1:
            phone.ask("POST", "/start")
            status = phone.wait()
            assert status["state"] == "done"
            kept = 2 if number == 3 else number
            assert status["message"] == f"{kept} photos"
            assert bool(status["warnings"]) == (number == 3)
            assert phone.ask("GET", "/model.glb")[1] == b"glTF %d" % kept
            phone.ask("POST", "/more")
            assert phone.ask("GET", "/model.glb")[0] == 404


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (ValueError("no overlap"), "no overlap"),
        (KeyError("secret"), "unexpected error"),
        (OSError(errno.ENOSPC, ""), "disk"),
    ],
)
def test_failed_scan(open_phone, error, message):
    def engine(photos, folder, log):
        raise error

    phone = open_phone(engine)
    phone.ask("POST", "/photos", _jpeg(number=1))
    phone.ask("POST", "/photos", _jpeg(number=2))
    phone.ask("POST", "/start")
    status = phone.wait()
    assert status["state"] == "failed"
    assert message in status["message"]
    assert "secret" not in status["message"]


def test_full_disk(open_phone, monkeypatch, tmp_path):
    phone = open_phone()
    write = Path.write_bytes

    def fails(path, data):
        write(path, data[:3])
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", fails)
        status, answer = phone.ask("POST", "/photos", _jpeg())
    assert (status, answer["error"]) == (507, "the disk of the computer is full")
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]
    assert phone.ask("POST", "/photos", _jpeg())[1]["photos"] == 1


def test_phone_that_leaves_during_an_upload(open_phone, capfd):
    phone = open_phone()
    head = f"POST /photos HTTP/1.1\r\nX-Phone3d-Key: {phone.server.key}\r\nContent-Length: 1000"
    with socket.create_connection(phone.server.server_address) as connection:
        connection.sendall(head.encode() + b"\r\n\r\n" + _jpeg())
        # Close with a reset, as when the phone loses the network.
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    assert phone.ask("GET", "/status")[1]["photos"] == 0
    time.sleep(0.2)
    assert capfd.readouterr().err == ""


def test_paths_outside_the_scan(open_phone):
    phone = open_phone()
    for path in ("/../phone.py", "/images/photo-01.jpg", "/%2e%2e/model.glb", "//model.glb"):
        assert phone.ask("GET", path)[0] == 404


def test_local_address_is_an_address():
    assert len(local_address().split(".")) == 4
