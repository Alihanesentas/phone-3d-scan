import numpy as np
import pytest

from phone3d.camera import orbit
from phone3d.cli import main
from phone3d.features import Features, detect, match
from phone3d.pose import (
    PoseError,
    direction_error_deg,
    relative_pose,
    rotation_error_deg,
    true_relative,
)
from phone3d.synthetic import Scene


def _turn(degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


@pytest.fixture(scope="module")
def photos():
    """Scene, cameras 15° apart and the features of their photos."""
    scene, cameras = Scene(), orbit(3, arc_deg=30, width=480, height=360)
    images = [scene.render(c, samples=1, noise=2.0, seed=i)[0] for i, c in enumerate(cameras)]
    return scene, cameras, [detect(image) for image in images]


def test_error_measures():
    assert rotation_error_deg(_turn(30), np.eye(3)) == pytest.approx(30)
    assert rotation_error_deg(_turn(1e-5), np.eye(3)) == pytest.approx(1e-5, rel=1e-3)
    assert rotation_error_deg(_turn(180), np.eye(3)) == pytest.approx(180)
    assert direction_error_deg(np.array([0, 0, 2.0]), np.array([0, 3.0, 0])) == pytest.approx(90)
    assert direction_error_deg(np.array([1.0, 0, 0]), np.array([-1.0, 0, 0])) == pytest.approx(180)


def test_true_relative_maps_one_camera_to_the_other():
    a, b = orbit(5)[1:3]
    R, t = true_relative(a, b)
    point = np.array([0.02, 0.03, 0.04])
    assert np.allclose(R @ a.transform(point) + t, b.transform(point))


def test_matches_show_the_same_surface_point(photos):
    scene, (a, b, _), (fa, fb, _) = photos
    pairs = match(fa, fb)
    assert len(pairs) > 200
    assert len(np.unique(pairs[:, 0])) == len(np.unique(pairs[:, 1])) == len(pairs)
    pixels = fa.pixels[pairs[:, 0]]
    depth = scene.depth(a, pixels)
    points = a.centre + depth[:, None] * a.rays(pixels)
    error = np.linalg.norm(b.project(points) - fb.pixels[pairs[:, 1]], axis=1)
    assert np.mean(error[depth > 0] < 2) > 0.95


def test_pose_from_photos_is_close_to_the_truth(photos):
    _, cameras, features = photos
    for i, j in ((0, 1), (1, 2), (0, 2)):
        pairs = match(features[i], features[j])
        a, b = features[i].pixels[pairs[:, 0]], features[j].pixels[pairs[:, 1]]
        pose = relative_pose(a, b, cameras[i].K, cameras[j].K)
        R, t = true_relative(cameras[i], cameras[j])
        assert rotation_error_deg(pose.R, R) < 0.5
        assert direction_error_deg(pose.t, t) < 1.0
        assert np.linalg.norm(pose.t) == pytest.approx(1)


def test_pose_survives_wrong_matches():
    rng = np.random.default_rng(0)
    a, b = orbit(24)[:2]
    points = rng.uniform([-0.1, -0.1, 0], [0.1, 0.1, 0.1], (200, 3))
    pa, pb = a.project(points), b.project(points)
    pb[:60] = rng.uniform([0, 0], [640, 480], (60, 2))
    pose = relative_pose(pa, pb, a.K, b.K)
    R, t = true_relative(a, b)
    # Without the robust refinement the few wrong matches near a line cost 0.36°.
    assert rotation_error_deg(pose.R, R) < 0.15
    assert direction_error_deg(pose.t, t) < 0.15
    assert pose.inliers[60:].mean() > 0.98
    assert pose.inliers[:60].mean() < 0.1


def test_unrelated_photos_have_no_pose():
    rng = np.random.default_rng(0)
    K = orbit(1)[0].K
    with pytest.raises(PoseError):
        relative_pose(rng.uniform(0, 480, (40, 2)), rng.uniform(0, 480, (40, 2)), K, K)
    with pytest.raises(PoseError):
        relative_pose(np.zeros((3, 2)), np.zeros((3, 2)), K, K)


def test_blank_photo_has_no_features():
    blank = detect(np.full((100, 100, 3), 128, np.uint8))
    assert len(blank) == 0
    assert match(blank, blank).shape == (0, 2)


def test_ratio_test_drops_repeated_patterns():
    e = np.eye(128, dtype=np.float32)
    a = Features(np.zeros((2, 2)), e[:2])
    twice = Features(np.zeros((3, 2)), np.stack([e[0], e[0], e[1]]))
    assert match(a, twice).tolist() == [[1, 2]]


def test_matches_follow_the_definition():
    rng = np.random.default_rng(3)
    a = rng.random((60, 128)).astype(np.float32)
    b = np.concatenate([a[:40] + 0.3 * rng.random((40, 128)), rng.random((50, 128)), a[:5]])
    a, b = (x / np.linalg.norm(x, axis=1, keepdims=True) for x in (a, b.astype(np.float32)))
    distance = np.linalg.norm(a[:, None] - b[None], axis=2)

    def clear(row: np.ndarray, j: int) -> bool:
        return row[j] < 0.8 * np.min(np.delete(row, j))

    wanted = [
        (i, j)
        for i, j in enumerate(distance.argmin(axis=1))
        if distance[:, j].argmin() == i and clear(distance[i], j) and clear(distance[:, j], i)
    ]
    found = match(Features(np.zeros((60, 2)), a), Features(np.zeros((95, 2)), b), 0.8)
    assert len(wanted) > 20
    assert [tuple(pair) for pair in found] == wanted


def test_pairs_command(tmp_path, capsys):
    out = str(tmp_path / "s")
    main(["synth", out, "--views", "12", "--width", "240", "--height", "180"])
    capsys.readouterr()
    main(["pairs", out, "--steps", "2"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("angle") and len(lines) == 3
    assert "of 11" in lines[1] and "of 10" in lines[2]
