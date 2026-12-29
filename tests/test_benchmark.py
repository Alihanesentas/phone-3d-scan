import json
import struct

import cv2
import numpy as np
import pytest

from phone3d import benchmark, truth
from phone3d.benchmark import Truth, _align_most, read_truth, run, score
from phone3d.bundle import Observations
from phone3d.camera import orbit
from phone3d.mesh import Mesh
from phone3d.scan import Result
from phone3d.sparse import Reconstruction, transformed
from phone3d.synthetic import Scene

TURN = cv2.Rodrigues(np.array([0.3, -0.5, 0.8]))[0]


def _ball(n: int = 40000) -> np.ndarray:
    points = np.random.default_rng(0).normal(size=(n, 3))
    return 0.1 * points / np.linalg.norm(points, axis=1, keepdims=True) + [0, 0, 0.05]


def _perfect() -> tuple[Result, Truth]:
    """A flawless reconstruction in units and axes of its own."""
    cameras = orbit(12)
    points = _ball()
    known = Truth({f"{i}.jpg": c for i, c in enumerate(cameras)}, points)
    some = points[:200]
    camera, point = np.repeat(np.arange(12), 200), np.tile(np.arange(200), 12)
    seen = Observations(camera, point, np.concatenate([c.project(some) for c in cameras]))
    K, R, t = (np.stack([getattr(c, name) for c in cameras]) for name in ("K", "R", "t"))
    model = Reconstruction(np.arange(12), K, R, t, some, np.zeros((200, 3), np.uint8), seen)
    shift = np.array([1.0, 2.0, 3.0])
    model = transformed(model, 5.0, TURN, shift)
    mesh = Mesh(5 * points @ TURN.T + shift, np.zeros((0, 3), int), np.zeros((len(points), 3)))
    return Result(list(known.cameras), model, mesh, mesh, True), known


def test_a_perfect_reconstruction_has_no_errors():
    found = score(*_perfect())
    assert found["placed"] == found["placed_right"] == 1
    assert found["rotation_worst_deg"] < 1e-6
    assert found["position_worst"] < 1e-9
    assert found["truth_reprojection_px"] < 1e-6
    assert found["accuracy"] < 1e-9
    assert found["precision"] == found["recall"] == found["fitted_f_score"] == 1


def test_a_photo_in_a_wrong_place_is_counted_and_does_not_spoil_the_rest():
    result, known = _perfect()
    result.model.t[3] += 20
    found = score(result, known)
    assert found["placed"] == 1
    assert found["placed_right"] == pytest.approx(11 / 12)
    assert found["position"] < 1e-6
    assert found["position_worst"] > 1


def test_missing_and_foreign_surface_are_told_apart():
    result, known = _perfect()
    half = result.mesh.vertices[known.points[:, 2] > 0.05]
    mesh = Mesh(half, result.mesh.faces, half)
    found = score(Result(result.names, result.model, mesh, mesh, True), known)
    assert found["precision"] == 1
    assert 0.4 < found["recall"] < 0.75
    far = np.concatenate([result.mesh.vertices, result.mesh.vertices + 50])
    mesh = Mesh(far, result.mesh.faces, far)
    found = score(Result(result.names, result.model, mesh, mesh, True), known)
    assert found["elsewhere"] == pytest.approx(0.5)
    assert found["recall"] == 1


def test_only_places_that_the_photos_show_are_wanted():
    front = dict(list(_perfect()[1].cameras.items())[:3])
    known = Truth(front, _ball(truth.POINTS))
    views = benchmark._views(known)
    normal = (known.points - [0, 0, 0.05]) / 0.1
    to_camera = np.stack([c.centre - known.points for c in front.values()])
    to_camera /= np.linalg.norm(to_camera, axis=2, keepdims=True)
    facing = np.sum(to_camera * normal, axis=2)  # cosine of the angle, for each photo
    assert np.mean(views[np.all(facing > 0.4, axis=0)] == 3) > 0.99
    assert np.mean(views[np.all(facing < 0, axis=0)] == 0) > 0.99


def test_alignment_follows_the_majority():
    good = np.random.default_rng(0).normal(size=(10, 3))
    target = 2 * good @ TURN.T + 1
    target[:3] += 30
    s, R, _ = _align_most(good, target, 0.01)
    assert s == pytest.approx(2)
    np.testing.assert_allclose(R, TURN, atol=1e-9)


def test_photos_to_scores(tmp_path):
    """Scene folder, reconstruction and scores together, with rendered photos."""
    cameras = orbit(14, width=480, height=360)
    entries = []
    (tmp_path / "photos").mkdir()
    scene = Scene()
    for i, camera in enumerate(cameras):
        rgb = scene.render(camera, samples=1, noise=1.0, seed=i)[0]
        jpeg = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        tiff = b"II" + struct.pack("<HI", 42, 8) + struct.pack("<HHHIII", 1, 0x8769, 4, 1, 26, 0)
        tiff += struct.pack("<HHHIHHI", 1, 0xA405, 3, 1, 30, 0, 0)
        exif = b"Exif\0\0" + tiff
        jpeg = jpeg[:2] + b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + jpeg[2:]
        (tmp_path / "photos" / f"{i:02d}.jpg").write_bytes(jpeg)
        entries.append(
            {
                "image": f"{i:02d}.jpg", "width": 480, "height": 360,
                "K": camera.K.tolist(), "R": camera.R.tolist(), "t": camera.t.tolist(),
            }
        )  # fmt: skip
    grid = np.random.default_rng(0).uniform([-0.15, -0.15, 0], [0.15, 0.15, 0.15], (400000, 3))
    surface = grid[(np.abs(scene.distance(grid)) < 0.0005) & (grid[:, 2] > 0.003)]
    truth.write_ply(tmp_path / "surface.ply", surface, np.zeros((len(surface), 3), np.uint8))
    data = {"whole_scene": False, "cameras": entries}
    (tmp_path / "truth.json").write_text(json.dumps(data))
    assert len(read_truth(tmp_path).cameras) == 14
    found = run(tmp_path)
    assert found["placed_right"] == 1
    assert found["rotation_deg"] < 0.1
    assert found["position"] < 0.002
    assert found["fitted_accuracy"] < 0.01
    assert found["seconds"] > 0
    assert found["peak_mb"] > 50


def test_navi_scene(tmp_path):
    source = tmp_path / "horse" / "multiview-00-phone"
    (source / "images").mkdir(parents=True)
    (source / "images" / "000.jpg").write_bytes(b"photo")
    (source.parent / "3d_scan").mkdir()
    (source.parent / "3d_scan" / "horse.obj").write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1/1/1 2/2/2 3/3/3 4/4/4\n"
    )
    camera = {"q": [1, 0, 0, 0], "t": [0, 0, 200.0], "focal_length": 3000.0}
    entry = {"filename": "000.jpg", "image_size": [3024, 4032], "camera": camera}
    (source / "annotations.json").write_text(json.dumps([entry]))
    assert truth.navi(source, tmp_path / "scene") == 1
    known = read_truth(tmp_path / "scene")
    np.testing.assert_allclose(known.cameras["000.jpg"].project(np.zeros(3)), [2015.5, 1511.5])
    np.testing.assert_allclose(known.points.min(0), [0, 0, 0], atol=0.01)
    np.testing.assert_allclose(known.points.max(0), [1, 1, 0], atol=0.01)
    assert known.points[:, 0].mean() == pytest.approx(0.5, abs=0.01)
    with pytest.raises(FileExistsError):
        truth.navi(source, tmp_path / "scene")


def test_eth3d_scene(tmp_path):
    source = tmp_path / "pipes"
    calibration, scans = source / "dslr_calibration_jpg", source / "dslr_scan_eval"
    photos = source / "images" / "dslr_images"
    for folder in (calibration, scans, photos):
        folder.mkdir(parents=True)
    (photos / "DSC_1.JPG").write_bytes(b"photo")
    (calibration / "cameras.txt").write_text(
        "# comment\n0 THIN_PRISM_FISHEYE 6048 4032 3400 3410 3030 2010 0.2 0.2 0 0 0 0 0 0\n"
    )
    (calibration / "images.txt").write_text("1 1 0 0 0 1 2 3 0 dslr_images/DSC_1.JPG\n1 2 -1\n")
    truth.write_ply(scans / "scan1.ply", np.array([[1.0, 0, 0]]), np.zeros((1, 3), np.uint8))
    (scans / "scan_alignment.mlp").write_text(
        '<MLMesh label="a" filename="scan1.ply">\n<MLMatrix44>\n'
        "0 -1 0 5\n1 0 0 6\n0 0 1 7\n0 0 0 1\n</MLMatrix44>"
    )
    assert truth.eth3d(source, tmp_path / "scene") == 1
    known = read_truth(tmp_path / "scene")
    assert known.whole_scene
    np.testing.assert_allclose(known.points, [[5, 7, 7]])
    np.testing.assert_allclose(known.cameras["DSC_1.JPG"].t, [1, 2, 3])
    assert known.cameras["DSC_1.JPG"].K[0, 2] == 3029.5
