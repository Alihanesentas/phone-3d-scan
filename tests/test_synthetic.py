import numpy as np
import pytest

from phone3d.camera import orbit
from phone3d.cli import main
from phone3d.dataset import read_cameras
from phone3d.synthetic import Box, Scene, Sphere, Table

GREY = (1.0, 1.0, 1.0)
SMALL = {"width": 160, "height": 120}


def _pixel_grid(camera):
    y, x = np.mgrid[0 : camera.height, 0 : camera.width]
    return np.stack([x, y], axis=-1).reshape(-1, 2).astype(float)


def test_solid_distances():
    points = np.array([[2.0, 0, 0], [0, 0, 0], [1, 1, 0]])
    assert np.allclose(Sphere((0, 0, 0), 1, GREY).distance(points), [1, -1, np.sqrt(2) - 1])
    box = Box((0, 0, 0), (2, 2, 2), 0, GREY)
    assert np.allclose(box.distance(np.array([[2.0, 0, 0], [0, 0, 0], [2, 2, 0]])), [1, -1, 2**0.5])
    turned = Box((0, 0, 0), (2, 2, 2), 45, GREY)
    assert np.isclose(turned.distance(np.array([[2.0, 0, 0]]))[0], 2 - np.sqrt(2))
    assert np.allclose(Table(1, GREY).distance(np.array([[0, 0, 0.5], [2, 0, 0]])), [0.5, 1])


def test_depth_points_lie_on_the_surface():
    scene = Scene()
    for camera in orbit(6, **SMALL):
        pixels = _pixel_grid(camera)
        depth = scene.depth(camera, pixels)
        seen = depth > 0
        assert seen.mean() > 0.5
        points = camera.centre + depth[seen, None] * camera.rays(pixels[seen])
        assert scene.distance(points).max() < 1e-9


def test_rays_do_not_pass_through_solids():
    scene, camera = Scene(), orbit(1, **SMALL)[0]
    pixels = _pixel_grid(camera)
    depth = scene.depth(camera, pixels)
    for fraction in (0.7, 0.8, 0.9, 0.97):
        points = camera.centre + fraction * depth[:, None] * camera.rays(pixels)
        for solid in scene.solids:
            assert solid.distance(points[depth > 0]).min() > 0


def test_normals_face_the_camera_and_have_unit_length():
    camera = orbit(1, **SMALL)[0]
    rays = camera.rays(_pixel_grid(camera))
    for solid in Scene().solids:
        s, normals = solid.hit(camera.centre, rays)
        hit = np.isfinite(s)
        assert hit.any()
        assert np.allclose(np.linalg.norm(normals[hit], axis=1), 1)
        assert np.einsum("ij,ij->i", normals[hit], rays[hit]).max() <= 1e-9


def test_a_surface_point_has_the_same_colour_in_every_view():
    scene = Scene()
    a, b = orbit(12)[:2]
    pixels = np.random.default_rng(0).uniform([80, 60], [560, 420], (400, 2))
    depth, colour = scene.trace(a.centre, a.rays(pixels))
    points = a.centre + depth[:, None] * a.rays(pixels)
    seen = np.isfinite(depth)
    rays = points[seen] - b.centre
    s, other = scene.trace(b.centre, rays)
    visible = np.abs(s - 1) < 1e-9
    assert visible.mean() > 0.5
    assert np.allclose(colour[seen][visible], other[visible], atol=1e-6)


def test_render_is_textured_and_repeatable():
    camera = orbit(1, **SMALL)[0]
    image, depth = Scene().render(camera, noise=2.0, seed=3)
    again, _ = Scene().render(camera, noise=2.0, seed=3)
    assert image.shape == (120, 160, 3) and image.dtype == np.uint8
    assert np.array_equal(image, again)
    assert image[depth > 0].std() > 15
    other, _ = Scene(seed=1).render(camera, noise=2.0, seed=3)
    assert not np.array_equal(image, other)


def test_synth_command_writes_a_dataset(tmp_path, capsys):
    out = tmp_path / "synth"
    main(["synth", str(out), "--views", "3", "--width", "160", "--height", "120"])
    cameras = read_cameras(out)
    assert sorted(p.name for p in (out / "images").iterdir()) == sorted(cameras)
    expected = orbit(3, **SMALL)[2]
    assert np.allclose(cameras["0002.png"].R, expected.R)
    assert np.load(out / "depth" / "0002.npy").shape == (120, 160)
    assert "3 views" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["synth", str(out)])
