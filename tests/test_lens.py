import cv2
import numpy as np
import pytest

from phone3d.bundle import Observations, adjust
from phone3d.camera import orbit
from phone3d.lens import Lens, find_lens, reconstruct_with_lens
from phone3d.sparse import Reconstruction, align, reconstruct
from phone3d.synthetic import Scene


def _bent(pixels, K, bend):
    """Where a lens with this distortion shows pixels (n, 2) of a perfect one."""
    x = (pixels - K[:2, 2]) / K[0, 0]
    return K[:2, 2] + K[0, 0] * x * (1 + bend * np.sum(x**2, axis=1, keepdims=True))


def _model(focal: float, bend: float, noise: float = 0.3, arc: float = 360) -> Reconstruction:
    """A reconstruction from pixels of a bent lens, with the focal length wrong by 1 / focal."""
    rng = np.random.default_rng(0)
    cameras = orbit(12, arc_deg=arc, width=1200, height=900)
    K, R, t = (np.stack([getattr(c, name) for c in cameras]) for name in ("K", "R", "t"))
    points = rng.uniform([-0.2, -0.2, 0], [0.2, 0.2, 0.12], (300, 3))
    pixel = np.concatenate([_bent(c.project(points), c.K, bend) for c in cameras])
    pixel += rng.normal(0, noise, pixel.shape)
    camera, point = np.repeat(np.arange(12), 300), np.tile(np.arange(300), 12)
    rows = rng.random(camera.size) < 0.5
    seen = Observations(camera[rows], point[rows], pixel[rows])
    assumed = Lens(1 / focal).intrinsics(K)
    R, t, points = adjust(assumed, R, t, points, seen, iterations=40)
    return Reconstruction(np.arange(12), assumed, R, t, points, np.zeros((300, 3), np.uint8), seen)


@pytest.mark.parametrize(("focal", "bend"), [(1.05, -0.05), (0.95, 0.06)])
def test_finds_focal_length_and_distortion(focal, bend):
    lens = find_lens(_model(focal, bend))
    assert lens.focal == pytest.approx(focal, abs=0.002)
    # Radii are measured in assumed focal lengths, which changes the unit of the number.
    assert lens.bend == pytest.approx(bend / focal**2, abs=0.004)


def test_leaves_a_good_lens_alone():
    assert find_lens(_model(1.0, 0.0)) is None


def test_says_nothing_when_the_photos_do_not_tell():
    assert find_lens(_model(1.05, 0.0, noise=3.0, arc=8)) is None


@pytest.mark.parametrize("photos", [[0, 1], [0, 1, 2]])
def test_few_photos_do_not_stop_the_scan(photos):
    """Two photos have no point in common with a third one."""
    model = _model(1.05, -0.05)
    rows = np.isin(model.seen.camera, photos)
    if len(photos) == 3:  # some points, but too few
        rows &= model.seen.point < 40
    seen = Observations(*(v[rows] for v in vars(model.seen).values()))
    poses = (v[photos] for v in (model.K, model.R, model.t))
    few = Reconstruction(np.array(photos), *poses, model.points, model.colours, seen)
    assert find_lens(few) is None


def test_straightening_undoes_the_distortion():
    K = orbit(1)[0].K
    pixels = np.random.default_rng(0).uniform([0, 0], [639, 479], (100, 2))
    back = Lens(bend=-0.1).straighten_pixels(_bent(pixels, K, -0.1), np.tile(K, (100, 1, 1)))
    np.testing.assert_allclose(back, pixels, atol=1e-6)


def test_straightened_photo_matches_straightened_pixels():
    K = orbit(1)[0].K
    lens, spot = Lens(bend=0.1), np.array([[560.0, 90.0]])
    seen = _bent(spot, K, 0.1)
    y, x = np.mgrid[0:480, 0:640]
    image = 255 * np.exp(-((x - seen[0, 0]) ** 2 + (y - seen[0, 1]) ** 2) / 50)
    straight = lens.straighten(image.astype(np.float32), K)
    centre = [np.sum(x * straight), np.sum(y * straight)] / np.sum(straight)
    np.testing.assert_allclose(centre, spot[0], atol=0.2)


def test_photos_from_a_bent_lens():
    """The whole way with pictures: the correction makes the camera positions right."""
    cameras = orbit(16, width=480, height=360)
    x, y = np.meshgrid(np.arange(480.0), np.arange(360.0))
    grid = np.stack([x.ravel(), y.ravel()], axis=1)
    images = []
    for i, camera in enumerate(cameras):
        rgb = Scene().render(camera, samples=1, noise=1.0, seed=i)[0]
        K = np.tile(camera.K, (len(grid), 1, 1))
        source = Lens(bend=-0.06).straighten_pixels(grid, K).reshape(360, 480, 2)
        images.append(cv2.remap(rgb, source.astype(np.float32), None, cv2.INTER_CUBIC))
    assumed = Lens(0.95).intrinsics(cameras[0].K)
    truth = np.stack([c.centre for c in cameras])

    def error(model) -> float:
        s, R, t = align(model.centres, truth[model.photos])
        return np.median(np.linalg.norm(s * model.centres @ R.T + t - truth[model.photos], axis=1))

    log = []
    model, straight = reconstruct_with_lens(images, assumed, log.append)
    assert any("lens corrected" in line for line in log), log
    assert len(model.photos) == len(straight) == 16
    assert model.K[0, 0, 0] == pytest.approx(cameras[0].K[0, 0], rel=0.01)
    assert error(model) < 0.001  # metres
    assert error(model) < error(reconstruct(images, assumed)) / 2
