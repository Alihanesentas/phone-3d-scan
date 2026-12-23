import json

import numpy as np
import pytest

from phone3d.colmap import ModelError, _quaternion, _rotation, export_model, import_model, main

K = [[500.0, 0.0, 319.5], [0.0, 510.0, 239.5], [0.0, 0.0, 1.0]]


def _turns(n: int) -> np.ndarray:
    """Random rotations, and half turns around each axis, where w is 0."""
    q = np.random.default_rng(0).normal(size=(n, 4))
    return np.array([_rotation(v) for v in q] + [np.diag(d) for d in _HALF_TURNS])


_HALF_TURNS = [(1.0, 1, 1), (1.0, -1, -1), (-1.0, 1, -1), (-1.0, -1, 1)]


@pytest.fixture
def dataset(tmp_path):
    entries = [
        {"image": f"{i:04d} a.png", "width": 640, "height": 480, "K": K, "R": R.tolist(), "t": t}
        for i, (R, t) in enumerate(zip(_turns(5), np.eye(9, 3).tolist(), strict=True))
    ]
    entries[3]["K"] = [[400.0, 0.0, 319.5], [0.0, 400.0, 239.5], [0.0, 0.0, 1.0]]
    folder = tmp_path / "dataset"
    folder.mkdir()
    (folder / "cameras.json").write_text(json.dumps(entries))
    return folder


def test_quaternion_of_known_turns():
    np.testing.assert_allclose(_quaternion(np.eye(3)), [1, 0, 0, 0])
    quarter_turn_around_z = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    half = np.sqrt(0.5)
    np.testing.assert_allclose(_quaternion(quarter_turn_around_z), [half, 0, 0, half])


def test_quaternion_round_trip():
    for R in _turns(200):
        np.testing.assert_allclose(_rotation(_quaternion(R)), R, atol=1e-12)


def test_round_trip(dataset, tmp_path):
    assert export_model(dataset, tmp_path / "model") == 9
    assert import_model(tmp_path / "model", tmp_path / "back") == 9
    before = json.loads((dataset / "cameras.json").read_text())
    after = json.loads((tmp_path / "back" / "cameras.json").read_text())
    for a, b in zip(before, after, strict=True):
        assert (a["image"], a["width"], a["height"]) == (b["image"], b["width"], b["height"])
        for key in "KRt":
            np.testing.assert_allclose(b[key], a[key], atol=1e-12)


def test_text_layout(dataset, tmp_path):
    export_model(dataset, tmp_path / "model")
    cameras = (tmp_path / "model" / "cameras.txt").read_text().splitlines()[1:]
    # Two different intrinsics; the principal point moves by half a pixel.
    assert cameras == [
        "1 PINHOLE 640 480 500.0 510.0 320.0 240.0",
        "2 PINHOLE 640 480 400.0 400.0 320.0 240.0",
    ]
    images = (tmp_path / "model" / "images.txt").read_text().splitlines()[1:]
    assert len(images) == 18
    assert set(images[1::2]) == {""}
    assert images[10] == "6 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 0005 a.png"
    assert (tmp_path / "model" / "points3D.txt").exists()


def test_import_with_2d_points(tmp_path):
    (tmp_path / "cameras.txt").write_text("# comment\n7 SIMPLE_PINHOLE 100 80 90 50 40\n")
    (tmp_path / "images.txt").write_text(
        "# comment\n2 1 0 0 0 1 2 3 7 b.jpg\n10.5 20.5 -1 3 4 12\n1 2 0 0 0 0 0 0 7 a.jpg\n\n"
    )
    assert import_model(tmp_path, tmp_path) == 2
    a, b = json.loads((tmp_path / "cameras.json").read_text())
    assert (a["image"], b["image"]) == ("a.jpg", "b.jpg")
    assert b["K"] == [[90, 0, 49.5], [0, 90, 39.5], [0, 0, 1]]
    assert b["t"] == [1, 2, 3]
    np.testing.assert_allclose(a["R"], np.eye(3))  # the quaternion was not of unit length


def test_refuses_what_it_cannot_express(dataset, tmp_path):
    (tmp_path / "cameras.txt").write_text("1 SIMPLE_RADIAL 100 80 90 50 40 0.1\n")
    (tmp_path / "images.txt").write_text("1 1 0 0 0 0 0 0 1 a.jpg\n\n")
    with pytest.raises(ModelError, match="image_undistorter"):
        import_model(tmp_path, tmp_path)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "images.bin").touch()
    with pytest.raises(ModelError, match="model_converter"):
        import_model(tmp_path / "bin", tmp_path)
    entries = json.loads((dataset / "cameras.json").read_text())
    entries[0]["K"][0][1] = 2.0
    (dataset / "cameras.json").write_text(json.dumps(entries))
    with pytest.raises(ModelError, match="skew"):
        export_model(dataset, tmp_path / "model")


def test_never_overwrites(dataset, tmp_path, capsys):
    model = str(tmp_path / "model")
    assert main(["export", str(dataset), model]) == 0
    assert "9 cameras written" in capsys.readouterr().out
    before = (dataset / "cameras.json").read_bytes()
    for command in (["export", str(dataset), model], ["import", model, str(dataset)]):
        with pytest.raises(SystemExit):
            main(command)
        assert "already exists" in capsys.readouterr().err
    assert (dataset / "cameras.json").read_bytes() == before
