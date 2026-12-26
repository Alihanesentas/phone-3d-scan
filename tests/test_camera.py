import numpy as np
import pytest

from phone3d.camera import intrinsics, look_at, orbit


def test_target_projects_to_the_image_centre():
    for camera in orbit(5, target=(0.1, -0.2, 0.3)):
        assert np.allclose(camera.project(np.array([0.1, -0.2, 0.3])), [319.5, 239.5])
        assert np.isclose(np.linalg.norm(camera.centre - [0.1, -0.2, 0.3]), 0.55)


def test_axes_are_right_handed_and_upright():
    camera = look_at([1, 0, 0], [0, 0, 0], intrinsics(640, 480, 60), 640, 480)
    assert np.allclose(camera.R @ camera.R.T, np.eye(3))
    assert np.isclose(np.linalg.det(camera.R), 1)
    x, y = camera.project(np.array([0, 0.1, 0.1]))  # right of the axis and above it
    assert x > 319.5 and y < 239.5


def test_rays_invert_project():
    camera = orbit(7)[3]
    pixels = np.random.default_rng(0).uniform([0, 0], [639, 479], (50, 2))
    points = camera.centre + 0.4 * camera.rays(pixels)
    assert np.allclose(camera.project(points), pixels)
    assert np.allclose(camera.transform(points)[:, 2], 0.4)


def test_points_behind_the_camera_have_no_pixel():
    camera = orbit(1)[0]
    behind = camera.centre - camera.R[2]
    assert np.isnan(camera.project(behind)).all()
    assert not camera.in_image(camera.project(behind))


def test_field_of_view():
    K = intrinsics(640, 480, 60)
    half_width_angle = np.degrees(np.arctan(320 / K[0, 0]))
    assert np.isclose(2 * half_width_angle, 60)


def test_orbit_arc_includes_both_ends():
    c = orbit(3, arc_deg=90, elevation_deg=0, target=(0, 0, 0))
    assert np.allclose(c[0].centre, [0.55, 0, 0])
    assert np.allclose(c[2].centre, [0, 0.55, 0])


def test_rejects_bad_views():
    with pytest.raises(ValueError):
        orbit(0)
    with pytest.raises(ValueError):
        look_at([0, 0, 1], [0, 0, 0], np.eye(3), 10, 10)
