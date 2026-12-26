import cv2
import numpy as np
import pytest

from phone3d.bundle import Observations
from phone3d.camera import Camera, orbit
from phone3d.dense import DepthMap
from phone3d.sparse import Reconstruction, transformed
from phone3d.synthetic import Scene, Sphere
from phone3d.table import object_box, put_on_table

SCALE = 1.7  # a reconstruction has no real unit


def _reconstruction(scene: Scene, tilt_deg=12.0) -> tuple[Reconstruction, list[np.ndarray]]:
    """Exact cameras, points and depth maps in a tilted, shifted and scaled world."""
    cameras = orbit(12, width=240, height=180)
    x, y = np.meshgrid(np.arange(240.0), np.arange(180.0))
    grid = np.stack([x.ravel(), y.ravel()], axis=1)
    rng = np.random.default_rng(0)
    points, depths = [], []
    for camera in cameras:
        depth = scene.depth(camera, grid)
        depth = np.where(depth > 0, depth + rng.normal(0, 0.0005, depth.shape), 0)
        some = rng.choice(np.flatnonzero(depth), 200)
        points.append(camera.centre + depth[some, None] * camera.rays(grid[some]))
        depths.append((SCALE * depth).reshape(180, 240).astype(np.float32))
    K, R, t = (np.stack([getattr(c, name) for c in cameras]) for name in ("K", "R", "t"))
    points = np.concatenate(points)
    none = np.zeros(0, int)
    seen = Observations(none, none, np.zeros((0, 2)))
    model = Reconstruction(np.arange(12), K, R, t, points, np.zeros_like(points), seen)
    turn = cv2.Rodrigues(np.radians([tilt_deg, 0, 0]))[0]
    return transformed(model, SCALE, turn, np.array([0.1, -0.2, 0.3])), depths


def _maps(model: Reconstruction, depths) -> list[DepthMap]:
    image = np.zeros((180, 240, 3), np.uint8)
    poses = zip(model.K, model.R, model.t, depths, strict=True)
    return [DepthMap(Camera(K, R, t, 240, 180), depth, image) for K, R, t, depth in poses]


@pytest.mark.parametrize("tilt_deg", [0.0, 12.0, -25.0])
def test_table_becomes_level(tilt_deg):
    model, table = put_on_table(_reconstruction(Scene(), tilt_deg)[0])
    assert table
    # All cameras of the orbit are equally high above the table.
    height = 0.05 + 0.55 * np.sin(np.radians(30))
    np.testing.assert_allclose(model.centres[:, 2] / SCALE, height, atol=0.002)


def test_box_holds_the_objects_and_not_the_table():
    model, depths = _reconstruction(Scene())
    model, table = put_on_table(model)
    low, high, resolution = object_box(_maps(model, depths), table)
    assert 0 < low[2] / SCALE < 0.008
    assert high[2] / SCALE == pytest.approx(0.1, abs=0.012)  # the tallest box
    assert np.all((high - low)[:2] / SCALE < 0.27)  # the table is 0.7 m wide
    assert 40 <= resolution <= 160


def test_empty_table():
    table_only = Scene(solids=tuple(s for s in Scene().solids if type(s).__name__ == "Table"))
    model, depths = _reconstruction(table_only)
    model, table = put_on_table(model)
    assert table
    assert object_box(_maps(model, depths), table) is None


def test_object_without_a_table():
    ball = Scene(solids=(Sphere((0.0, 0.0, 0.05), 0.12, (0.8, 0.8, 0.8)),))
    model = _reconstruction(ball)[0]
    same, table = put_on_table(model)
    assert table is None
    assert same is model
