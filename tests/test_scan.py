import http.client
import json
import struct
import threading
import time

import cv2
import numpy as np
import pytest

from phone3d import scan
from phone3d.bundle import Observations
from phone3d.camera import orbit
from phone3d.export import read_ply
from phone3d.phone import Server, qr_text
from phone3d.sparse import Reconstruction, ReconstructionError, align
from phone3d.synthetic import Scene

FOCAL_35MM = 30  # what the default field of view of 60° comes to, within 0.1 %


def _photo(rgb: np.ndarray, focal: int | None) -> bytes:
    """A JPEG with the focal length in its metadata, as a phone writes it."""
    jpeg = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    if focal is None:
        return jpeg
    tiff = b"II" + struct.pack("<HI", 42, 8)
    tiff += struct.pack("<HHHIII", 1, 0x8769, 4, 1, 26, 0)
    tiff += struct.pack("<HHHIHHI", 1, 0xA405, 3, 1, focal, 0, 0)
    exif = b"Exif\0\0" + tiff
    return jpeg[:2] + b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + jpeg[2:]


@pytest.fixture(scope="module")
def walk():
    """Cameras all around the scene and their photos."""
    scene, cameras = Scene(), orbit(16, width=480, height=360)
    images = [scene.render(c, samples=1, noise=1.0, seed=i)[0] for i, c in enumerate(cameras)]
    return scene, cameras, images


def test_scan_from_upload_to_model(walk, tmp_path, monkeypatch):
    scene, cameras, images = walk
    results = []
    put = scan.put_on_table
    monkeypatch.setattr(scan, "put_on_table", lambda m: results.append(put(m)) or results[-1])
    server = Server(("127.0.0.1", 0), tmp_path, scan.scan_photos)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()

    def ask(method, path, body=None):
        connection = http.client.HTTPConnection(*server.server_address[:2], timeout=30)
        connection.request(method, path, body, {"X-Phone3d-Key": server.key})
        answer = connection.getresponse()
        assert answer.status == 200
        return answer.read()

    try:
        for i, image in enumerate(images):
            ask("POST", "/photos", _photo(image, None if i == 3 else FOCAL_35MM))
        ask("POST", "/start")
        while (status := json.loads(ask("GET", "/status")))["state"] == "running":
            time.sleep(0.2)
        assert status["state"] == "done", status
        assert status["message"].endswith("from 16 of 16 photos")
        assert status["warnings"] == ["no focal length recorded in photo-04.jpg"]
        assert ask("GET", "/model.glb").startswith(b"glTF")
        assert b"<canvas" in ask("GET", "/model.html")
    finally:
        server.shutdown()
        server.server_close()
    [(model, table)] = results
    assert table
    s, R, t = align(model.centres, np.stack([c.centre for c in cameras]))
    assert R[2, 2] > np.cos(np.radians(2))  # up is up
    lowest = []
    for name in ("model", "everything"):
        stored = read_ply(server.scan.folder / f"{name}.ply")
        assert len(stored.triangles) > 1000
        points = s * stored.points @ R.T + t
        assert np.median(np.abs(scene.distance(points))) < 0.002  # metres
        lowest.append(points[:, 2].min())
        width = np.ptp(points[:, 0])
        assert (width < 0.3) == (name == "model")  # the table is 0.7 m wide
    assert 0 < lowest[0] < 0.012  # the object is cut just above the table


def test_photos_that_do_not_overlap(walk, tmp_path):
    images = walk[2]
    paths = [tmp_path / f"{i}.jpg" for i in (0, 8)]
    for path, image in zip(paths, (images[0], images[8]), strict=True):
        path.write_bytes(_photo(image, None))
    log = []
    with pytest.raises(ReconstructionError):
        scan.scan_photos(paths, tmp_path, log.append)
    assert any("assuming a focal length" in line for line in log)


def test_damaged_files_are_left_out(walk, tmp_path):
    paths = [tmp_path / f"{i}.jpg" for i in range(8)]
    for path, image in zip(paths, walk[2], strict=False):
        path.write_bytes(_photo(image, FOCAL_35MM))
    paths[0].write_bytes(b"")
    paths[7].write_bytes(paths[7].read_bytes()[:500])  # ends before the picture
    log = []
    assert scan.scan_photos(paths, tmp_path, log.append).endswith("from 6 of 8 photos")
    left_out = [line for line in log if "cannot be read" in line]
    assert [line[-5:] for line in left_out] == ["0.jpg", "7.jpg"]


def test_only_damaged_files(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"not a photo")
    with pytest.raises(ValueError, match="fewer than 2"):
        scan.scan_photos([tmp_path / "a.jpg"], tmp_path, print)


@pytest.mark.parametrize("roll_deg", [0, 90, -90])
def test_up_is_up_however_the_phone_was_held(roll_deg):
    cameras = orbit(12)
    c, s = np.cos(np.radians(roll_deg)), np.sin(np.radians(roll_deg))
    roll = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    K, R, t = (np.stack([getattr(c, name) for c in cameras]) for name in ("K", "R", "t"))
    seen = Observations(np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)))
    points = np.random.default_rng(0).normal(0, 0.1, (50, 3))
    model = Reconstruction(np.arange(12), K, roll @ R, t @ roll.T, points, points, seen)
    height = scan.upright(model).centres[:, 2]
    np.testing.assert_allclose(height, height[0], atol=1e-6)
    assert height[0] > 0


def test_reduced_photo_keeps_its_field_of_view():
    image, scale = scan._reduced(np.zeros((3000, 4000, 3), np.uint8))
    assert (image.shape, scale) == ((900, 1200, 3), 0.3)
    np.testing.assert_allclose(scan._intrinsics(3000 * scale, image)[:2, 2], [599.5, 449.5])


def test_qr_code_reads_back():
    url = "http://192.168.1.23:8765/#abcdefghijklmnopqrstuv"
    pixels = {" ": (255, 255), "▀": (0, 255), "▄": (255, 0), "█": (0, 0)}
    rows = []
    for line in qr_text(url).splitlines():
        pairs = np.array([pixels[c] for c in line[len("\x1b[30;107m") : -len("\x1b[0m")]])
        rows += [pairs[:, 0], pairs[:, 1]]
    image = np.kron(np.array(rows, np.uint8), np.ones((8, 8), np.uint8))
    assert cv2.QRCodeDetector().detectAndDecode(image)[0] == url


def test_folder_command(walk, tmp_path, capsys):
    photos, out = tmp_path / "photos", tmp_path / "out"
    photos.mkdir()
    for i, image in enumerate(walk[2][:6]):  # a quarter of the way around is enough here
        (photos / f"IMG_{i + 8}.JPG").write_bytes(_photo(image, None))
    assert [p.name for p in scan.photos_in(photos)][:3] == ["IMG_8.JPG", "IMG_9.JPG", "IMG_10.JPG"]
    assert scan.main([str(photos), str(out), "--focal", str(FOCAL_35MM)]) == 0
    text = capsys.readouterr().out
    assert "from 6 of 6 photos" in text
    assert "no photos for" in text  # the rest of the way around
    assert {"model.glb", "everything.html", "model.ply"} <= {p.name for p in out.iterdir()}
    with pytest.raises(SystemExit):
        scan.main([str(photos), str(out)])
    assert "not an empty folder" in capsys.readouterr().err


def test_folder_without_usable_photos(tmp_path, capsys):
    (tmp_path / "IMG_1.HEIC").touch()
    (tmp_path / "._IMG_2.JPG").touch()  # left behind by macOS on other disks
    with pytest.raises(SystemExit):
        scan.main([str(tmp_path), str(tmp_path / "out")])
    assert "sips" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
